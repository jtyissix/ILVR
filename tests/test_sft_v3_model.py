import copy
import pytest
import torch
from torch import nn

from sft_v3.sft1.config import WarmupConfig
from sft_v3.sft1.model import WarmupModel
from sft_v3.sft2.config import Stage2Config
from sft_v3.sft2.model import LatentModel
from tests.interaction_fixtures import TinyDecoder
from tests import test_sft1_model as stage1
from tests import test_sft2_model as stage2


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(1207)


def make_model(stage, native=False, **changes):
    values = dict(kv_cache_layer=2, fusion_dim=16, fusion_heads=2, fusion_ffn_dim=32,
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


@pytest.mark.parametrize('stage', [1, 2])
def test_kv_history_is_selected_layer_actual_causal_cache(stage):
    model = make_model(stage)
    fixture = stage1 if stage == 1 else stage2
    batch, features = fixture.example_batch()
    observed = {}
    original_chunk = model.executor.chunk
    def record(*args, **kwargs):
        hidden, cache = original_chunk(*args, **kwargs)
        keys, values = cache[model.recipe.kv_cache_layer - 1]
        before = sum(k.shape[2] for k in keys)
        observed[before] = (torch.cat(keys, dim=2), torch.cat(values, dim=2))
        return hidden, cache
    model.executor.chunk = record
    trajectory = model.trajectory(batch, features, capture_history=True)
    for row, segments in enumerate(batch['segments']):
        for index, segment in enumerate(segments):
            before = segment['position']
            mask = batch['attention_mask'][row, :before]
            for actual, full in zip(trajectory.kv_states[row, index], observed[before]):
                torch.testing.assert_close(actual, full[row, :, mask])
                assert actual.requires_grad
    assert not model.trajectory(batch, features).kv_states
    assert not hasattr(model.interaction, 'text_projection')
    assert not hasattr(model.interaction.kv_attention, 'k')
    assert not hasattr(model.interaction.kv_attention, 'v')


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
        assert grads['interaction.kv_attention.q.weight'].norm() > 0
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
