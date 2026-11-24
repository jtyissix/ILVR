import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from sft_v3.metadata import warmup_identity
from sft_v3.sft1.data import WarmupDataset
from sft_v3.sft2.data import Stage2Dataset
from sft_v3.sft2.teacher import (teacher_spec, validate_teacher_cache, TeacherTargetReader,
                               _target_path, _write_shard, prepare_teacher_cache, LEGACY_FORMAT)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def cache_config(tmp_path):
    config = SimpleNamespace(kv_cache_layer=21, prepared_dir=str(tmp_path / 'prepared'), warmup_path=str(tmp_path / 'warmup'),
                             teacher_cache_dir=str(tmp_path / 'teacher'), attention_backend='sdpa',
                             min_image_pixels=3136, max_image_pixels=6272, prepare_log_seconds=5)
    dump(Path(config.warmup_path) / 'warmup_recipe.json', {'format': 'sft1-kv-cache-v3', 'export_id': 'new-export'})
    dump(Path(config.prepared_dir) / 'manifest.json', {'records_sha256': 'declared-record-hash'})
    return config


@pytest.mark.parametrize('Dataset,stage', [(WarmupDataset, 'sft1_warmup'), (Stage2Dataset, 'sft2_latent')])
def test_prepared_loader_never_hashes_or_validates_sources(tmp_path, Dataset, stage):
    from src.sft1.data import CACHE_VERSION as V1
    from src.sft2.data import CACHE_VERSION as V2
    dump(tmp_path / 'manifest.json', {'stage': stage, 'version': V1 if stage == 'sft1_warmup' else V2,
                                     'records_sha256': 'intentionally-not-a-file-hash', 'samples': 1,
                                     'image_stats': {'/nonexistent/image.png': [1, 2]}})
    (tmp_path / 'records.jsonl').write_text('{"source": "missing-raw-source", "length": 1}\n', encoding='utf-8')
    with patch('src.sft1.data.file_hash', side_effect=AssertionError('hash scan')), \
            patch('src.sft1.data.WarmupDataset.validate_sources', side_effect=AssertionError('source scan')):
        assert len(Dataset(tmp_path)) == 1


def test_teacher_startup_reads_only_manifest_and_targets_are_lazy(tmp_path):
    config = cache_config(tmp_path)
    spec = teacher_spec(config)
    dump(Path(config.teacher_cache_dir) / 'manifest.json', {**spec, 'complete': True})
    record_id = 'a' * 64
    with patch('src.sft2.teacher._source_inventory', side_effect=AssertionError('source scan')), \
            patch('src.sft2.teacher._validate_entry', side_effect=AssertionError('tensor scan')):
        assert validate_teacher_cache(config)['identity'] == spec['identity']
        reader = TeacherTargetReader(config.teacher_cache_dir)
        with pytest.raises(ValueError, match=record_id):
            reader(record_id)
        path = _target_path(config.teacher_cache_dir, spec['identity'], record_id)
        path.parent.mkdir(parents=True)
        target = torch.randn(2, 8)
        save_file({'targets': target}, str(path))
        torch.testing.assert_close(reader(record_id), target)


def test_generation_identity_changes_but_existing_fixed_targets_remain_reusable(tmp_path):
    config = cache_config(tmp_path)
    original = teacher_spec(config)
    config.subtask_frequencies = {'comt': {'task': 100}}
    assert teacher_spec(config) == original
    dump(Path(config.teacher_cache_dir) / 'manifest.json', {**original, 'complete': True})
    dump(Path(config.warmup_path) / 'warmup_recipe.json', {'format': 'sft1-kv-cache-v3', 'export_id': 'other-export'})
    assert teacher_spec(config)['identity'] != original['identity']
    assert validate_teacher_cache(config)['identity'] == original['identity']
    dump(Path(config.warmup_path) / 'warmup_recipe.json', {'format': 'sft1-warmup-v1'})
    with pytest.raises(ValueError, match='SFT1 v3 export'):
        warmup_identity(config.warmup_path)


def test_legacy_cache_is_reused_without_hashes_dataset_teacher_or_cuda(tmp_path):
    from src.sft2.teacher import _relative_file
    config = cache_config(tmp_path)
    identity, record_id = 'cached-teacher-identity', 'a' * 64
    directory = Path(config.teacher_cache_dir)
    dump(directory / 'manifest.json', {'format': LEGACY_FORMAT, 'identity': identity,
        'manifest_sha256': 'not-rechecked', 'sources': [{'path': '/missing/old/model'}],
        'records': {record_id: {'sha256': 'not-rechecked'}}, 'hidden_size': 8})
    snapshot = (directory / 'manifest.json').read_bytes()
    with patch('sft_v3.sft2.data.Stage2Dataset', side_effect=AssertionError('dataset scan')), \
            patch('sft_v3.sft2.teacher.teacher_spec', side_effect=AssertionError('teacher comparison')), \
            patch('sft_v3.sft2.teacher._load_teacher', side_effect=AssertionError('teacher load')), \
            patch('torch.cuda.device_count', side_effect=AssertionError('CUDA discovery')), \
            patch('src.sft2.teacher._source_inventory', side_effect=AssertionError('source scan')), \
            patch('src.sft2.teacher._file_hash', side_effect=AssertionError('tensor hash')), \
            patch('src.sft2.teacher._validate_entry', side_effect=AssertionError('tensor scan')):
        result = prepare_teacher_cache(config)
        assert result['identity'] == identity and 'records' not in result
        reader = TeacherTargetReader(directory)
        # Missing targets are diagnosed only when the batch actually requests one.
        with pytest.raises(ValueError, match=record_id):
            reader(record_id)
        path = directory / _relative_file(identity, record_id)
        path.parent.mkdir(parents=True)
        target = torch.randn(2, 8)
        save_file({'action_states': target}, str(path))
        torch.testing.assert_close(reader(record_id), target)
        with patch('sft_v3.sft2.teacher.read_json', side_effect=AssertionError('worker manifest reread')):
            torch.testing.assert_close(TeacherTargetReader(directory, result)(record_id), target)
    assert (directory / 'manifest.json').read_bytes() == snapshot


def test_default_teacher_path_prefers_legacy_then_existing_v2(tmp_path):
    from sft_v3.sft2.config import Stage2Config
    def resolved(**kwargs):
        return Stage2Config(prepared_dir='prepared', **kwargs).resolve_paths(tmp_path).teacher_cache_dir
    old, newer = tmp_path / 'prepared/teacher', tmp_path / 'prepared/teacher_v2'
    assert resolved() == str(old)
    dump(newer / 'manifest.json', {})
    assert resolved() == str(newer)
    dump(old / 'manifest.json', {})
    assert resolved() == str(old)
    assert resolved(teacher_cache_dir='custom/teacher') == str(tmp_path / 'custom/teacher')


def test_explicit_teacher_shard_resumes_without_recomputing_completed_records(tmp_path):
    config = cache_config(tmp_path)
    spec = teacher_spec(config)
    rows = [{'record_id': 'b' * 64, 'actions': []}, {'record_id': 'c' * 64, 'actions': [1]}]
    with patch('sft_v3.sft2.teacher._load_teacher', return_value=object()) as load, \
            patch('sft_v3.sft2.teacher._extract_record', return_value=torch.ones(1, 8)) as extract:
        _write_shard(config, rows, spec, 8, 0)
        _write_shard(config, rows, spec, 8, 0)
        assert load.call_count == extract.call_count == 1
    dump(Path(config.teacher_cache_dir) / 'manifest.json', {**spec, 'complete': True})
    reader = TeacherTargetReader(config.teacher_cache_dir)
    assert reader('b' * 64).shape == (0, 8)
    assert reader('c' * 64).eq(1).all()


def test_existing_v2_teacher_is_reused_even_with_different_layer_and_missing_warmup(tmp_path):
    from sft_v3.sft2.teacher import V2_FORMAT
    config = cache_config(tmp_path)
    config.warmup_path = '/missing/warmup'
    config.kv_cache_layer = 9
    identity, record_id = 'old-v2-targets', 'd' * 64
    directory = Path(config.teacher_cache_dir)
    dump(directory / 'manifest.json', {'format': V2_FORMAT, 'complete': True, 'identity': identity})
    path = _target_path(directory, identity, record_id)
    path.parent.mkdir(parents=True)
    target = torch.randn(2, 8)
    save_file({'targets': target}, str(path))
    with patch('sft_v3.sft2.teacher._load_teacher', side_effect=AssertionError('No teacher load')), \
            patch('torch.cuda.device_count', side_effect=AssertionError('No CUDA startup')):
        assert prepare_teacher_cache(config)['identity'] == identity
    torch.testing.assert_close(TeacherTargetReader(directory)(record_id), target)
