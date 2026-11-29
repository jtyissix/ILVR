"""History detachment changes only the Interaction read's backward boundary."""
import copy
import importlib
import json
from types import SimpleNamespace

import pytest
import torch

from sft_v2.history import prefix_history
from sft_v3.history import cache_interaction
from tests import test_sft1_model as stage1
from tests import test_sft2_model as stage2
from tests.test_sft_v2_model import make_model as make_v2
from tests.test_sft_v3_model import make_model as make_v3


@pytest.fixture(autouse=True)
def small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(20261129)


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('stage', [1, 2])
def test_detach_config_is_opt_in_and_requires_a_boolean(version, stage, tmp_path):
    module = importlib.import_module(f'sft_v{version}.sft{stage}.config')
    Config = module.WarmupConfig if stage == 1 else module.Stage2Config
    assert Config().validate().detach_history is False
    assert Config(detach_history=True).validate().detach_history is True
    path = tmp_path / 'config.json'
    path.write_text(json.dumps({'detach_history': True}), encoding='utf-8')
    assert Config.load(path).detach_history is True
    for invalid in ('false', 0, 1, None):
        with pytest.raises(ValueError, match='detach_history'):
            Config(detach_history=invalid).validate()


@pytest.mark.parametrize('detach', [False, True])
def test_v2_detaches_only_the_history_read_not_original_hidden_or_interaction(detach):
    model = make_v2(1, detach_history=detach)
    first = torch.randn(2, 4, 24, requires_grad=True)
    second = torch.randn(2, 3, 24, requires_grad=True)
    chunks = [(0, first), (4, second)]
    mask = torch.tensor([[False, True, True, True, True, False, True], [True] * 7])
    history = prefix_history(chunks, 0, 6, mask, detach=detach)
    expected = torch.cat((first[0, 1:], second[0, :1]))
    torch.testing.assert_close(history, expected, atol=0, rtol=0)
    assert history.requires_grad is not detach

    latents = torch.randn(1, 16, 24, requires_grad=True)
    result = model.interaction(history[None], latents, torch.ones(1, len(history), dtype=torch.bool))
    result.square().sum().backward()
    assert latents.grad.norm() > 0
    assert model.interaction.text_attention.k.weight.grad.norm() > 0
    assert model.interaction.text_attention.v.weight.grad.norm() > 0
    if detach:
        assert first.grad is None and second.grad is None
        # The decoder may still train from other uses of these same tensors.
        (first.square().sum() + second.square().sum()).backward()
        torch.testing.assert_close(first.grad, 2 * first)
        torch.testing.assert_close(second.grad, 2 * second)
    else:
        assert first.grad[0, 1:].norm() > 0 and second.grad[0, 0].norm() > 0
        assert first.grad[1].count_nonzero() == second.grad[1].count_nonzero() == 0
        assert first.grad[0, 0].count_nonzero() == second.grad[0, 1:].count_nonzero() == 0
    assert chunks[0][1] is first and chunks[1][1] is second
    assert first.requires_grad and second.requires_grad


@pytest.mark.parametrize('detach', [False, True])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_v3_detaches_only_interaction_read_and_preserves_original_cache(detach, checkpointing):
    model = make_v3(1, detach_history=detach, activation_checkpointing=checkpointing)
    cache = tuple((tuple(torch.randn(2, 1, length, 8, requires_grad=True) for length in (7, 5)),
                   tuple(torch.randn(2, 1, length, 8, requires_grad=True) for length in (7, 5)))
                  for _ in range(2))
    original = tuple(tensor for layer in cache for chunks in layer for tensor in chunks)
    batch = {'attention_mask': torch.ones(2, 15, dtype=torch.bool),
             'position_ids': torch.arange(15)[None, None].expand(3, 2, -1)}
    batch['attention_mask'][1, 4] = False
    latents = torch.randn(1, 16, 24, requires_grad=True)
    result, _ = cache_interaction(model.interaction, model.decoder, cache, batch, [1], 12,
                                  latents, model.recipe)
    result.square().sum().backward()
    assert latents.grad.norm() > 0
    assert model.interaction.kv_attention.q.weight.grad.norm() > 0
    assert model.interaction.kv_attention.out.weight.grad.norm() > 0
    assert all(tensor.grad is None for chunks in cache[0] for tensor in chunks)
    if detach:
        assert all(tensor.grad is None for tensor in original)
        # A separate decoder loss can still use the original, attached cache.
        sum(tensor.square().sum() for tensor in original).backward()
        for tensor in original:
            torch.testing.assert_close(tensor.grad, 2 * tensor)
    else:
        for chunks in cache[1]:
            for tensor in chunks:
                assert tensor.grad[1].norm() > 0
                assert tensor.grad[0].count_nonzero() == 0
            assert chunks[0].grad[1, :, 4].count_nonzero() == 0
    remaining = tuple(tensor for layer in cache for chunks in layer for tensor in chunks)
    assert all(left is right and right.requires_grad for left, right in zip(original, remaining))


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('stage', [1, 2])
@pytest.mark.parametrize('checkpointing', [False, True])
def test_both_stages_keep_forward_values_and_trainable_branches(version, stage, checkpointing):
    make_model = make_v2 if version == 2 else make_v3
    original = make_model(stage, detach_history=False, activation_checkpointing=checkpointing)
    fixture = stage1 if stage == 1 else stage2
    specs = [(1, [[3], 'image', [4], 'image', [5, 90]])] if stage == 1 else [
        (1, [[3], 'action', 'helper', [4], 'action', 'helper', [5, 90]])]
    batch, features = fixture.example_batch(specs)
    observations = []
    for detach in (False, True):
        model = copy.deepcopy(original)
        model.recipe.detach_history = detach
        seen = []

        def observe_history(_module, inputs):
            memories = inputs[:1] if version == 2 else inputs[1:3]
            seen.append(tuple(value.requires_grad for value in memories))

        handle = model.interaction.register_forward_pre_hook(observe_history)
        output = model(batch, features)
        handle.remove()
        assert seen and all(all(flag is not detach for flag in flags) for flags in seen)
        losses = {'ce': output} if stage == 1 else output
        observations.append({name: loss.detach().clone() for name, loss in losses.items()})
        sum(losses.values()).backward()
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        assert model.decoder.embed_tokens.weight.grad.norm() > 0
        assert model.decoder.layers[1].self_attn.k_proj.weight.grad.norm() > 0
        assert model.decoder.layers[1].self_attn.v_proj.weight.grad.norm() > 0
        attention = model.interaction.text_attention if version == 2 else model.interaction.kv_attention
        assert attention.q.weight.grad.norm() > 0 and attention.out.weight.grad.norm() > 0
        if stage == 1:
            assert model.warmup_adapter.input_projection.weight.grad.norm() > 0
        else:
            assert model.aux_decoder.layers[0].self_attn.q_proj.weight.grad.norm() > 0
    for name in observations[0]:
        torch.testing.assert_close(observations[1][name], observations[0][name], atol=0, rtol=0)


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('warmup_detach', [False, True])
def test_warmup_export_loads_into_detached_stage2(version, warmup_detach, tmp_path):
    from transformers import Qwen2_5_VLForConditionalGeneration
    from tests.test_interaction_qwen import tiny_qwen
    from tests.test_sft1_data import real_qwen_processor

    warmup_config_module = importlib.import_module(f'sft_v{version}.sft1.config')
    warmup_model_module = importlib.import_module(f'sft_v{version}.sft1.model')
    checkpoint_module = importlib.import_module(f'sft_v{version}.sft1.checkpoint')
    stage2_config_module = importlib.import_module(f'sft_v{version}.sft2.config')
    stage2_model_module = importlib.import_module(f'sft_v{version}.sft2.model')
    processor = real_qwen_processor()
    mc = tiny_qwen().config
    mc.vocab_size = len(processor.tokenizer)
    mc.image_token_id, mc.vision_start_token_id, mc.vision_end_token_id = 12, 10, 11
    mc.pad_token_id, mc.eos_token_id = processor.tokenizer.pad_token_id, 9
    full = Qwen2_5_VLForConditionalGeneration(mc)
    knobs = dict(fusion_dim=16, fusion_heads=2, fusion_ffn_dim=32, attention_backend='sdpa',
                 min_image_pixels=3136, max_image_pixels=6272, max_seq_length=512)
    if version == 3:
        knobs['kv_cache_layer'] = 2
    warmup_config = warmup_config_module.WarmupConfig(**knobs, detach_history=warmup_detach)
    warmup = warmup_model_module.WarmupModel(full.model, full.lm_head, mc, warmup_config)
    bundle = tmp_path / 'warmup'
    checkpoint_module.export_warmup(SimpleNamespace(module=warmup), full.visual, processor,
                                   bundle, warmup_config, 'initial')
    # Existing exports predate this field, rather than explicitly opting out.
    recipe_path = bundle / 'warmup_recipe.json'
    recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
    metadata_path = bundle / 'interaction_config.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    assert metadata['detach_history'] is warmup_detach
    if not warmup_detach:
        recipe['config'].pop('detach_history')
        metadata.pop('detach_history')
        recipe_path.write_text(json.dumps(recipe), encoding='utf-8')
        metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
    config = stage2_config_module.Stage2Config(
        **knobs, warmup_path=str(bundle), detach_history=True,
        prepared_dir=str(tmp_path / 'prepared')).validate().resolve_paths()
    stage2_config_module.validate_local_inputs(config)
    student, visual = stage2_model_module.load_training_components(config, torch.device('cpu'))
    assert student.recipe.detach_history is True
    for name, value in warmup.interaction.state_dict().items():
        torch.testing.assert_close(student.interaction.state_dict()[name], value.to(torch.bfloat16))
    assert all(parameter.requires_grad for parameter in student.parameters())
    assert all(not parameter.requires_grad for parameter in visual.parameters())

    stage2_checkpoint = importlib.import_module(f'sft_v{version}.sft2.checkpoint')
    exported = tmp_path / 'stage2'
    stage2_checkpoint.export_stage2(SimpleNamespace(module=student), visual, processor,
                                   exported, config, recipe['export_id'], 'teacher')
    interaction_metadata = json.loads((exported / 'interaction_config.json').read_text(encoding='utf-8'))
    stage2_recipe = json.loads((exported / 'stage2_recipe.json').read_text(encoding='utf-8'))
    assert interaction_metadata['detach_history'] is True
    assert stage2_recipe['config']['detach_history'] is True


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('stage', [1, 2])
def test_resume_accepts_old_false_signature_but_rejects_detach_change(version, stage, tmp_path):
    from tests.test_sft2_checkpoint import LocalEngine

    module = importlib.import_module(f'sft_v{version}.sft{stage}.config')
    cp = importlib.import_module(f'sft_v{version}.sft{stage}.checkpoint')
    Config = module.WarmupConfig if stage == 1 else module.Stage2Config
    config = Config().resolve_paths()
    args = ('dataset', 'initial') if stage == 1 else ('dataset', 'initial', 'teacher')
    signature = cp.resume_signature(config, *args)
    legacy = config.to_dict()
    legacy.pop('detach_history')
    legacy_config = SimpleNamespace(deepspeed=config.deepspeed, to_dict=lambda: copy.deepcopy(legacy))
    assert cp.resume_signature(legacy_config, *args) == signature
    engine = LocalEngine()
    engine.step()
    cp.save_training(engine, tmp_path, 1, 2, signature, *args[1:])
    assert cp.load_training(LocalEngine(), tmp_path, signature, *args[1:]) == (1, 2)
    config.detach_history = True
    changed = cp.resume_signature(config, *args)
    assert changed != signature
    with pytest.raises(ValueError, match='Resume rejected'):
        cp.load_training(LocalEngine(), tmp_path, changed, *args[1:])
