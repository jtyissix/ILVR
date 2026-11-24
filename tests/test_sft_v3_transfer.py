from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from sft_v3.sft1.config import WarmupConfig
from sft_v3.sft1.model import WarmupModel
from sft_v3.sft1.checkpoint import export_warmup
from sft_v3.sft2.config import Stage2Config, validate_local_inputs
from sft_v3.sft2.model import load_training_components
from sft_v3.sft2.checkpoint import export_stage2
from sft_v3.metadata import read_json, warmup_identity
from sft_v3.sft2.teacher import _write_shard, teacher_spec, _atomic_json
from sft_v3.sft2.data import Stage2Collator
from src.sft1.data import WarmupCollator, _processor_identity
from src.sft2.data import prepare_sample
from src.sft2.tokens import load_processor
from sft_v3.sft1.train import encode_images
from tests.test_sft1_data import real_qwen_processor
from tests.test_interaction_qwen import tiny_qwen
from tests.test_sft2_checkpoint import LocalEngine


@pytest.mark.parametrize('legacy_cache', [False, True])
def test_real_processor_legacy_record_v2_teacher_transfer_losses_and_export(tmp_path, monkeypatch, legacy_cache):
    from transformers import Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(1)
    torch.manual_seed(37)
    processor = real_qwen_processor()
    mc = tiny_qwen().config
    mc.vocab_size = len(processor.tokenizer)
    mc.image_token_id, mc.vision_start_token_id, mc.vision_end_token_id = 12, 10, 11
    mc.pad_token_id, mc.eos_token_id = processor.tokenizer.pad_token_id, 9
    full = Qwen2_5_VLForConditionalGeneration(mc)
    knobs = dict(kv_cache_layer=2, fusion_dim=16, fusion_heads=2, fusion_ffn_dim=32, attention_backend='sdpa',
                 min_image_pixels=3136, max_image_pixels=6272, max_seq_length=512)
    warmup_config = WarmupConfig(**knobs)
    warmup = WarmupModel(full.model, full.lm_head, mc, warmup_config)
    bundle = tmp_path / 'warmup'
    export_warmup(SimpleNamespace(module=warmup), full.visual, processor, bundle, warmup_config, 'initial')
    config = Stage2Config(**knobs, warmup_path=str(bundle), prepared_dir=str(tmp_path / 'prepared'),
                          teacher_cache_dir=str(tmp_path / 'teacher')).validate().resolve_paths()
    validate_local_inputs(config)
    Image.new('RGB', (56, 56), 'red').save(tmp_path / 'question.png')
    Image.new('RGB', (84, 56), 'blue').save(tmp_path / 'helper.png')
    # Two actions/helpers make the second teacher target depend on the first interaction.
    sample = {'text_input': 'question', 'image_input': ['question.png'], 'original_final_answer': '7',
              'sequence_plan': [
                  {'type': 'text', 'content': [{'sub_type': 'analysis', 'content': 'reason'},
                                             {'sub_type': 'action', 'content': 'SHORT', 'original_text': 'look'}]},
                  {'type': 'latent', 'helper_image': 'helper.png'},
                  {'type': 'text', 'content': [{'sub_type': 'analysis', 'content': 'reason'},
                                             {'sub_type': 'action', 'content': 'SHORT', 'original_text': 'look'}]},
                  {'type': 'latent', 'helper_image': 'helper.png'},
                  {'type': 'text', 'content': 'answer 7', 'is_final_answer': True}]}
    source = dict(name='tiny', image_root=str(tmp_path), plan_field='sequence_plan', require_structured_actions=True)
    stage2_processor = load_processor(config)
    record = prepare_sample(sample, source, stage2_processor, mc.to_dict(), 512)
    record.update(source='tiny', source_line=1)
    manifest = {'records_sha256': 'unchanged-prepared-id', 'processor_identity': _processor_identity(stage2_processor)}
    spec = teacher_spec(config, manifest)
    teacher_collator = WarmupCollator(processor, mc.to_dict(), {'processor_identity': _processor_identity(processor)})
    monkeypatch.setattr('sft_v3.sft2.teacher._load_teacher',
                        lambda *args: (warmup, full.visual, teacher_collator, torch.device('cpu')))
    _write_shard(config, [record], spec, 64, 0)
    _atomic_json(Path(config.teacher_cache_dir) / 'manifest.json', {**spec, 'complete': True})
    if legacy_cache:
        from safetensors.torch import save_file
        from src.sft2.teacher import CACHE_FORMAT as LEGACY_FORMAT, _relative_file
        from sft_v3.sft2.teacher import TeacherTargetReader
        targets = TeacherTargetReader(config.teacher_cache_dir)(record['record_id'])
        old_path = Path(config.teacher_cache_dir) / _relative_file(spec['identity'], record['record_id'])
        old_path.parent.mkdir(parents=True)
        save_file({'action_states': targets}, str(old_path))
        _atomic_json(Path(config.teacher_cache_dir) / 'manifest.json', {
            'format': LEGACY_FORMAT, 'identity': spec['identity'], 'hidden_size': 64,
            'records': {record['record_id']: {'file': _relative_file(spec['identity'], record['record_id'])}}})
    student, visual = load_training_components(config, torch.device('cpu'))
    for name, value in warmup.interaction.state_dict().items():
        torch.testing.assert_close(student.interaction.state_dict()[name], value.to(torch.bfloat16))
    student.float()
    visual.float()
    collator = Stage2Collator(stage2_processor, student.model_config.to_dict(), manifest, config.teacher_cache_dir)
    batch = collator([record])
    assert batch['teacher_targets'].shape == (1, 2, 64)
    losses = student(batch, encode_images(visual, batch))
    assert set(losses) == {'ce', 'visual', 'action_words', 'action_state'}
    assert all(torch.isfinite(loss).all() for loss in losses.values())
    sum(losses.values()).backward()
    assert student.interaction.kv_attention.q.weight.grad.norm() > 0
    assert all(p.grad is None for p in visual.parameters())
    export = tmp_path / 'stage2'
    export_stage2(SimpleNamespace(module=student), visual, stage2_processor, export, config,
                  warmup_identity(bundle), spec['identity'])
    recipe = read_json(export / 'stage2_recipe.json')
    assert recipe['training_format'] == 'sft2-kv-cache-v3'
    assert recipe['history_policy'] == 'selected_layer_post_rope_kv_before_interaction_v3'
    # Existing SFT3 only needs the unchanged backbone and boundary export interface.
    from src.sft2.checkpoint import FORMAT
    assert recipe['format'] == FORMAT
    from src.sft3.config import Stage3Config, validate_local_inputs as validate_stage3
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'manifest.json').write_text('{}', encoding='utf-8')
    (prepared / 'records.jsonl').write_text('{}\n', encoding='utf-8')
    stage3 = Stage3Config(stage2_path=str(export), prepared_dir=str(prepared)).resolve_paths()
    validate_stage3(stage3)
    from src.sft3.model import load_training_components as load_stage3
    from src.sft3.data import Stage3Collator, load_processor as stage3_processor
    stage3.attention_backend = 'sdpa'
    stage3.min_image_pixels, stage3.max_image_pixels = 3136, 6272
    relaxed, stage3_visual = load_stage3(stage3, torch.device('cpu'))
    relaxed.float()
    stage3_visual.float()
    relaxed_batch = Stage3Collator(stage3_processor(stage3), relaxed.model_config.to_dict(),
                                   manifest, stage3)([record])
    assert len(relaxed_batch['visual']['image_grid_thw']) == 1
    relaxed_losses = relaxed(relaxed_batch, encode_images(stage3_visual, relaxed_batch))
    assert all(torch.isfinite(loss).all() for loss in relaxed_losses.values())
    sum(relaxed_losses.values()).backward()
    assert relaxed.decoder.embed_tokens.weight.grad.norm() > 0
    assert not hasattr(relaxed, 'interaction')


@pytest.mark.parametrize('stage', [1, 2])
def test_checkpoint_restores_rng_and_optimizer_and_sampling_changes_reject_resume(tmp_path, stage):
    from sft_v3.sft1 import checkpoint as cp1
    from sft_v3.sft2 import checkpoint as cp2
    cp = cp1 if stage == 1 else cp2
    Config = WarmupConfig if stage == 1 else Stage2Config
    config = Config().resolve_paths()
    args = ('dataset', 'initial') if stage == 1 else ('dataset', 'initial', 'teacher')
    signature = cp.resume_signature(config, *args)
    engine = LocalEngine()
    engine.step()
    identities = args[1:]
    cp.save_training(engine, tmp_path, 1, 2, signature, *identities)
    engine.step()
    expected = {name: value.clone() for name, value in engine.module.state_dict().items()}
    restored = LocalEngine()
    assert cp.load_training(restored, tmp_path, signature, *identities) == (1, 2)
    restored.step()
    for name, value in expected.items():
        torch.testing.assert_close(restored.module.state_dict()[name], value, atol=0, rtol=0)
    config.subtask_frequencies = {'comt': {'task': .5}}
    different = cp.resume_signature(config, *args)
    with pytest.raises(ValueError, match='Resume rejected'):
        cp.load_training(restored, tmp_path, different, *identities)
