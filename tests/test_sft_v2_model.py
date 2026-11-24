import copy
import pytest
import torch
from torch import nn

from sft_v2.history import prefix_history
from sft_v2.sft1.config import WarmupConfig
from sft_v2.sft1.model import WarmupModel
from sft_v2.sft2.config import Stage2Config
from sft_v2.sft2.model import LatentModel
from tests.interaction_fixtures import TinyDecoder
from tests import test_sft1_model as stage1
from tests import test_sft2_model as stage2


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(1207)


def make_model(stage, native=False, **changes):
    values = dict(fusion_dim=16, fusion_heads=2, fusion_ffn_dim=32,
                  attention_backend='sdpa', ce_chunk_size=3, activation_checkpointing=False)
    values.update(changes)
    config = (WarmupConfig if stage == 1 else Stage2Config)(**values)
    cls = WarmupModel if stage == 1 else LatentModel
    if native:
        from tests.test_interaction_qwen import tiny_qwen
        full = tiny_qwen()
        return cls(full.model, full.lm_head, full.config, config)
    module = stage1 if stage == 1 else stage2
    return cls(TinyDecoder(), nn.Linear(24, 96, bias=False), module.model_config(), config)


def test_history_excludes_padding_and_future_and_keeps_gradients():
    first = torch.randn(2, 4, 8, requires_grad=True)
    second = torch.randn(2, 3, 8, requires_grad=True)
    mask = torch.tensor([[0, 1, 1, 1, 1, 0, 1], [1] * 7], dtype=torch.bool)
    result = prefix_history([(0, first), (4, second)], 0, 6, mask)
    torch.testing.assert_close(result, torch.cat([first[0, 1:], second[0, :1]]))
    result.sum().backward()
    assert first.grad[1].count_nonzero() == second.grad[1].count_nonzero() == 0
    assert first.grad[0, 0].count_nonzero() == second.grad[0, 1:].count_nonzero() == 0
    assert first.grad[0, 1:].eq(1).all() and second.grad[0, 0].eq(1).all()


@pytest.mark.parametrize('stage', [1, 2])
def test_full_history_includes_prompt_images_previous_interactions_and_latents(stage):
    model = make_model(stage)
    fixture = stage1 if stage == 1 else stage2
    batch, features = fixture.example_batch()
    # Legacy local spans are ignored, even if they contain impossible positions.
    for segments in batch['segments']:
        for segment in segments:
            segment['text'] = [10 ** 9]
    trajectory = model.trajectory(batch, features, capture_history=True)
    for row, segments in enumerate(batch['segments']):
        for index, segment in enumerate(segments):
            pos = segment['position']
            expected = trajectory.hidden[row, :pos][batch['attention_mask'][row, :pos]]
            torch.testing.assert_close(trajectory.text_states[row, index], expected)
    assert not model.trajectory(batch, features).text_states
    assert not any('image' in name or name.startswith(('score_', 'gate_'))
                   for name, _ in model.interaction.named_parameters())


@pytest.mark.parametrize('stage', [1, 2])
@pytest.mark.parametrize('native', [False, True])
def test_incremental_recompute_and_checkpoint_values_and_gradients(stage, native):
    original = make_model(stage, native=native)
    fixture = stage1 if stage == 1 else stage2
    specs = [(1, [[3], 'image', [4], 'image', [5, 90]])] if stage == 1 else [
        (1, [[3], 'action', 'helper', [4], 'action', 'helper', [5, 90]])]
    batch, features = fixture.example_batch(specs, hidden=64 if native else 24)
    observations = []
    for execution, checkpointing in [('incremental', False), ('incremental', True), ('recompute', True)]:
        model = copy.deepcopy(original)
        model.recipe.execution = execution
        model.recipe.activation_checkpointing = checkpointing
        model.executor.activation_checkpointing = checkpointing
        if stage == 2:
            model.aux_executor.activation_checkpointing = checkpointing
        output = model(batch, features)
        loss = output if stage == 1 else sum(output.values())
        loss.backward()
        grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        assert all(torch.isfinite(value).all() for value in grads.values())
        assert grads['interaction.text_attention.k.weight'].norm() > 0
        assert grads['decoder.embed_tokens.weight'].norm() > 0
        observations.append((loss.detach(), grads))
    for loss, grads in observations[1:]:
        torch.testing.assert_close(loss, observations[0][0], atol=2e-4, rtol=2e-4)
        for name in grads:
            torch.testing.assert_close(grads[name], observations[0][1][name], atol=3e-4, rtol=3e-3, msg=name)


@pytest.mark.parametrize('method', [
    'test_overlapping_cross_sample_interaction_blocks_match_individual_gradients',
    'test_future_text_and_other_samples_cannot_leak_into_current_interaction',
    'test_zero_helper_batch_and_masked_dummy_have_valid_gradients',
    'test_ce_includes_first_text_after_each_image_and_final_answer',
])
def test_stage1_preserved_invariants(method):
    suite = stage1.WarmupModelTests(method)
    suite.make_model = lambda **changes: make_model(1, **changes)
    getattr(suite, method)()


@pytest.mark.parametrize('method', [
    'test_overlapping_batch_events_match_individual_losses_and_gradients',
    'test_checkpoint_does_not_retain_full_sequence_storage_per_latent_step',
    'test_helper_prior_intentionally_changes_b_and_visual_but_not_preceding_action',
    'test_visual_inputs_are_previous_outputs_not_teacher_features_or_shifted_states',
    'test_current_action_losses_do_not_update_future_interaction',
    'test_no_actions_no_helpers_and_dummy_losses_are_zero_with_complete_gradients',
    'test_action_without_helper_is_supported',
    'test_future_answer_and_other_row_do_not_change_current_prior_path',
])
def test_stage2_preserved_invariants(method):
    suite = stage2.LatentModelTests(method)
    suite.make_model = lambda **changes: make_model(2, **changes)
    getattr(suite, method)()
