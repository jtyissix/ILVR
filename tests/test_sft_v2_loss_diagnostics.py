import copy
import json

import pytest
import torch

from sft_v2.sft2.diagnostics import LossGradientProbe, activation_gradients
from src.sft2.train import combined_loss
from src.sft2_offload.numerics import NumericalGuard


def test_separate_objectives_identify_finite_forward_with_bad_backward():
    parameter = torch.nn.Parameter(torch.tensor([0., 2.]))
    action = parameter * 2
    visual = action * 3
    nodes = [("action", action), ("visual", visual)]
    action_loss = action.square().sum()
    visual_loss = visual.sqrt().sum()
    assert torch.isfinite(visual_loss)
    action_stats = activation_gradients(action_loss, nodes)
    visual_stats = activation_gradients(visual_loss, nodes)
    assert action_stats[0]["finite"]
    assert not action_stats[1]["connected"]
    assert all(not entry["finite"] for entry in visual_stats)
    assert parameter.grad is None
    # A bad visual objective can propagate through an earlier action node.
    (action_loss + visual_loss).backward()
    assert not torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("checkpointing", [False, True])
def test_probe_preserves_training_gradients_and_does_not_run_parameter_hooks(tmp_path, checkpointing):
    from tests.test_sft_v2_model import make_model
    from tests.test_sft2_model import example_batch

    torch.set_num_threads(1)
    torch.manual_seed(731)
    original = make_model(2, detach_history=True, activation_checkpointing=checkpointing)
    model = copy.deepcopy(original)
    batch, features = example_batch([(1, [[3], "action", "helper", [4], "action", "helper", [5, 90]])])
    counts = {"ce": 31, "visual": 32, "action_words": 6, "action_state": 2}
    weights = {"ce": 1., "visual": .5, "action_words": 1., "action_state": 2.}
    expected_losses = original(batch, features)
    (combined_loss(expected_losses, counts, weights, 16, 4) / 16).backward()
    guard = NumericalGuard(tmp_path, "cpu")
    guard.context = {"update": 12, "microbatch": 2, "record_ids": ["fixture"]}
    guard.install_trajectory(model)
    probe = LossGradientProbe(guard, update=12, microbatch=2)
    probe.install(model)
    calls = []
    handles = []
    for name, parameter in model.named_parameters():
        handles.append(parameter.register_hook(lambda grad, name=name: calls.append(("tensor", name))))
        handles.append(parameter.register_post_accumulate_grad_hook(
            lambda parameter, name=name: calls.append(("accumulate", name))))
    losses = model(batch, features)
    combined = combined_loss(losses, counts, weights, 16, 4)
    rng = torch.random.get_rng_state().clone()
    probe.run(losses, counts, weights, 16, 4, combined)
    assert not calls
    assert all(parameter.grad is None for parameter in model.parameters())
    assert probe.trajectory is None
    assert torch.equal(rng, torch.random.get_rng_state())
    (combined / 16).backward()
    assert calls
    for handle in handles:
        handle.remove()
    for (name, parameter), (_, reference) in zip(model.named_parameters(), original.named_parameters()):
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0, msg=name)
    report = json.loads(next((tmp_path / "numerics").glob("loss-probe-*.json")).read_text())
    assert set(report["objectives"]) == {*weights, "combined"}
    assert report["record_ids"] == ["fixture"]
    entries = report["objectives"]["visual"]["nodes"]
    assert any(entry["node"].startswith("visual[") and entry["connected"] for entry in entries)
    assert any(entry["node"].startswith("action[") and entry["connected"] for entry in entries)
    assert all(not item["nonfinite_nodes"] for item in report["objectives"].values())


def test_disabled_and_nonselected_probe_are_noops(tmp_path, monkeypatch):
    monkeypatch.delenv("ILVR_LOSS_PROBE_UPDATE", raising=False)
    monkeypatch.delenv("ILVR_LOSS_PROBE_MICROBATCH", raising=False)
    guard = NumericalGuard(tmp_path, "cpu")
    probe = LossGradientProbe.from_environment(guard, 16)
    probe.install(object())
    probe.run(None, None, None, None, None, None)
    guard.context = {"update": 11, "microbatch": 2}
    LossGradientProbe(guard, 12, 2).run(None, None, None, None, None, None)
    assert not list((tmp_path / "numerics").iterdir())
    monkeypatch.setenv("ILVR_LOSS_PROBE_UPDATE", "12")
    monkeypatch.setenv("ILVR_LOSS_PROBE_MICROBATCH", "2")
    assert LossGradientProbe.from_environment(guard, 16).microbatch == 2
    monkeypatch.setenv("ILVR_LOSS_PROBE_MICROBATCH", "16")
    with pytest.raises(ValueError, match="GAS"):
        LossGradientProbe.from_environment(guard, 16)


def test_leaf_targets_are_rejected():
    parameter = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="non-leaf"):
        activation_gradients(parameter.sum(), [("parameter", parameter)])
