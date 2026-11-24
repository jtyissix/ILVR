import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sft_v3.sft1.config import WarmupConfig
from sft_v3.sft2.config import Stage2Config, interaction_kwargs
from sft_v3.metadata import INTERACTION_FORMAT, HISTORY_POLICY
from sft_v3.sft2.teacher import teacher_spec
from sft_v3.launcher import main
from src.sft1.data import processor_settings


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def minimal_config(tmp_path, stage):
    from src.sft1.data import CACHE_VERSION as V1
    from src.sft2.data import CACHE_VERSION as V2, TOKENIZATION_POLICY
    from src.sft2.tokens import BOUNDARY_POLICY
    shared = dict(kv_cache_layer=2, prepared_dir=str(tmp_path / 'prepared'), output_dir=str(tmp_path / 'output'))
    backbone = dict(hidden_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, rope_scaling={'mrope_section': [1, 0, 1]})
    if stage == 1:
        config = WarmupConfig(**shared, model_path=str(tmp_path / 'model')).resolve_paths()
    else:
        config = Stage2Config(**shared, warmup_path=str(tmp_path / 'warmup')).resolve_paths()
        root = Path(config.warmup_path)
        for name in ('interaction.safetensors', 'warmup_adapter.safetensors', 'warmup_adapter_config.json'):
            dump(root / name, {})
        dump(root / 'warmup_recipe.json', {'format': 'sft1-kv-cache-v3', 'export_id': 'v2-export'})
        dump(root / 'interaction_config.json', {'format': INTERACTION_FORMAT, 'history_policy': HISTORY_POLICY,
                                              'kv_cache_layer': config.kv_cache_layer, 'kwargs': interaction_kwargs(config, backbone)})
    dump(Path(config.model_path) / 'config.json', backbone)
    manifest = {'stage': 'sft1_warmup' if stage == 1 else 'sft2_latent', 'version': V1 if stage == 1 else V2,
                'records_sha256': 'existing-records-hash', 'samples': 1, 'interaction_tokens': 3,
                'length_max': 10, 'process_settings': processor_settings(config)}
    if stage == 2:
        manifest.update(action_latents=4, visual_latents=16, pool_grid=4,
                        tokenization_policy=TOKENIZATION_POLICY, boundary_policy=BOUNDARY_POLICY)
    dump(Path(config.prepared_dir) / 'manifest.json', manifest)
    dump(Path(config.prepared_dir) / 'records.jsonl', {'source': 'comt', 'segments': [], 'length': 10})
    if stage == 2:
        dump(Path(config.teacher_cache_dir) / 'manifest.json', {**teacher_spec(config), 'complete': True})
    return config


@pytest.mark.parametrize('stage', [1, 2])
def test_training_startup_never_calls_legacy_preflight_or_source_scans(tmp_path, monkeypatch, stage):
    config = minimal_config(tmp_path, stage)
    def forbidden(*args, **kwargs):
        raise AssertionError('Training must not scan or prepare data')
    for target in ('src.sft1.prepare.prepare', 'src.sft2.prepare.prepare',
                   'src.sft1.data.file_hash', 'src.sft1.data._source_inventory',
                   'src.sft2.teacher.prepare_teacher_cache', 'src.sft2.teacher.validate_teacher_cache'):
        monkeypatch.setattr(target, forbidden)
    monkeypatch.setattr(f'sft_v3.sft{stage}.data.load_processor', lambda config: None)
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    train = importlib.import_module(f'sft_v3.sft{stage}.train').train
    with pytest.raises(RuntimeError, match='CUDA'):
        train(config)


@pytest.mark.parametrize('stage', [1, 2])
def test_launcher_dispatches_only_torchrun_without_prepare_subprocess(tmp_path, monkeypatch, stage):
    config = minimal_config(tmp_path, stage)
    filename = tmp_path / 'config.json'
    dump(filename, config.to_dict())
    calls = []
    monkeypatch.setattr('torch.cuda.device_count', lambda: 2)
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('sft_v3.launcher.subprocess.run', run)
    monkeypatch.setattr('sft_v3.sft2.data.Stage2Dataset',
                        lambda *a, **kw: pytest.fail('Existing teacher must bypass dataset loading'))
    monkeypatch.setattr('sft_v3.sft2.teacher._write_shard',
                        lambda *a, **kw: pytest.fail('Existing teacher must not be regenerated'))
    assert main(f'sft{stage}', ['--config', str(filename)]) == 0
    assert len(calls) == 1
    assert 'torch.distributed.run' in calls[0]
    assert f'sft_v3.sft{stage}.train' in calls[0]
    assert '--nproc_per_node=2' in calls[0]


@pytest.mark.parametrize('failure', [False, True])
def test_missing_teacher_is_generated_before_torchrun_and_failure_stops_launch(tmp_path, monkeypatch, failure):
    config = minimal_config(tmp_path, 2)
    (Path(config.teacher_cache_dir) / 'manifest.json').unlink()
    filename = tmp_path / 'config.json'
    dump(filename, config.to_dict())
    events = []
    def generate(*args, **kwargs):
        events.append('teacher')
        if failure:
            raise RuntimeError('Teacher worker failed')
    monkeypatch.setattr('sft_v3.sft2.teacher._write_shard', generate)
    class Dataset:
        manifest = json.loads((Path(config.prepared_dir) / 'manifest.json').read_text())
        records = [{'record_id': 'a' * 64, 'actions': []}]
        def __len__(self):
            return 1
    monkeypatch.setattr('sft_v3.sft2.data.Stage2Dataset', lambda *args: Dataset())
    monkeypatch.setattr('torch.cuda.device_count', lambda: 1)
    def launch(*args, **kwargs):
        events.append('train')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('sft_v3.launcher.subprocess.run', launch)
    if failure:
        with pytest.raises(RuntimeError, match='Teacher worker failed'):
            main('sft2', ['--config', str(filename)])
        assert events == ['teacher']
    else:
        assert main('sft2', ['--config', str(filename)]) == 0
        assert events == ['teacher', 'train']


@pytest.mark.parametrize('stage', [1, 2])
def test_run_builds_missing_subtask_index_once_before_training(tmp_path, monkeypatch, stage):
    from sft_v3.sampling import SamplingPlan
    config = minimal_config(tmp_path, stage)
    config.subtask_fields = {'comt': 'type'}
    config.subtask_frequencies = {'comt': {'selection': 1}}
    source = tmp_path / 'source.jsonl'
    dump(source, {'type': 'selection', 'image_input': '/nonexistent/image.png'})
    config.sources[0]['path'] = str(source)
    records = Path(config.prepared_dir) / 'records.jsonl'
    dump(records, {'source': 'comt', 'source_line': 1, 'segments': [], 'length': 10})
    original = records.read_bytes()
    filename = tmp_path / 'config.json'
    dump(filename, config.to_dict())
    monkeypatch.setattr('torch.cuda.device_count', lambda: 1)
    def launch(*args, **kwargs):
        dataset_class = importlib.import_module(f'sft_v3.sft{stage}.data')
        Dataset = dataset_class.WarmupDataset if stage == 1 else dataset_class.Stage2Dataset
        dataset = Dataset(config.prepared_dir)
        assert SamplingPlan(dataset.records, config, dataset.manifest).labels == ['selection']
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('sft_v3.launcher.subprocess.run', launch)
    monkeypatch.setattr('src.sft1.data.file_hash', lambda *args: pytest.fail('No checksum pass'))
    monkeypatch.setattr('sft_v3.sft2.teacher._write_shard', lambda *args: pytest.fail('Reuse existing teacher'))
    assert main(f'sft{stage}', ['--config', str(filename)]) == 0
    index = Path(config.subtask_index)
    snapshot = (index.read_bytes(), index.stat().st_mtime_ns)
    source.unlink()
    monkeypatch.setattr('sft_v3.sampling.build_subtask_index', lambda *args: pytest.fail('Do not rebuild index'))
    assert main(f'sft{stage}', ['--config', str(filename)]) == 0
    assert snapshot == (index.read_bytes(), index.stat().st_mtime_ns)
    assert records.read_bytes() == original


def test_index_build_failure_prevents_training_dispatch(tmp_path, monkeypatch):
    config = minimal_config(tmp_path, 1)
    config.subtask_fields = {'comt': 'type'}
    config.sources[0]['path'] = str(tmp_path / 'missing.jsonl')
    dump(Path(config.prepared_dir) / 'records.jsonl',
         {'source': 'comt', 'source_line': 1, 'segments': [], 'length': 10})
    filename = tmp_path / 'config.json'
    dump(filename, config.to_dict())
    monkeypatch.setattr('sft_v3.launcher.subprocess.run', lambda *a, **kw: pytest.fail('Must not launch'))
    with pytest.raises(FileNotFoundError):
        main('sft1', ['--config', str(filename)])
    assert not Path(config.subtask_index).exists()


@pytest.mark.parametrize('stage', [1, 2])
def test_sampling_report_needs_neither_checkpoint_nor_gpu(tmp_path, monkeypatch, stage, capsys):
    config = minimal_config(tmp_path, stage)
    filename = tmp_path / 'config.json'
    config.sources[0]['path'] = '/does/not/exist.jsonl'
    dump(filename, config.to_dict())
    monkeypatch.setattr('torch.cuda.device_count', lambda: pytest.fail('Report must not initialize CUDA'))
    assert main(f'sft{stage}', ['--config', str(filename), '--sampling-report']) == 0
    assert json.loads(capsys.readouterr().out)['epoch_samples'] == 1
