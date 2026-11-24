"""Reuse published teacher targets directly; generate only when no cache exists."""
import json
import multiprocessing
from pathlib import Path
import time

from src.interaction.data import stable_hash
from src.sft2.teacher import _writer_lock, _extract_record, _relative_file, CACHE_FORMAT as LEGACY_FORMAT
from ..metadata import read_json, warmup_identity, INTERACTION_FORMAT, HISTORY_POLICY

CACHE_FORMAT = 'sft2-action-teacher-kv-cache-v3'
V2_FORMAT = 'sft2-action-teacher-full-history-v2'


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    temporary.replace(path)


def teacher_spec(config, dataset_manifest=None):
    manifest = dataset_manifest or read_json(Path(config.prepared_dir) / 'manifest.json')
    body = {'format': CACHE_FORMAT, 'warmup_export_id': warmup_identity(config.warmup_path),
            'records_sha256': manifest['records_sha256'], 'history_policy': HISTORY_POLICY,
            'kv_cache_layer': config.kv_cache_layer,
            'target': 'last_layer_after_original_action_last_token', 'dtype': 'float32',
            'attention_backend': config.attention_backend,
            'min_image_pixels': config.min_image_pixels, 'max_image_pixels': config.max_image_pixels}
    return {**body, 'identity': stable_hash(body)}


def read_cache_manifest(directory):
    """Read the published cache header, without verifying its inventory or hashes.

    Targets are fixed supervision from the teacher that produced this cache.
    The current student's initialization/architecture need not match that teacher.
    Legacy manifests were atomically published after completion and have no
    `complete` field. Drop their large inventory before retaining the header.
    """
    path = Path(directory) / 'manifest.json'
    manifest = read_json(path)
    if manifest.get('format') not in (CACHE_FORMAT, V2_FORMAT, LEGACY_FORMAT):
        raise ValueError(f'Unsupported teacher cache layout: {path}')
    if manifest['format'] in (CACHE_FORMAT, V2_FORMAT) and manifest.get('complete') is not True:
        raise ValueError(f'Teacher cache was not completed: {path}')
    identity = manifest.get('identity')
    if not isinstance(identity, str) or not identity or identity in ('.', '..') or '/' in identity or '\\' in identity:
        raise ValueError(f'Invalid teacher cache identity: {path}')
    return {key: manifest[key] for key in ('format', 'identity', 'hidden_size', 'samples', 'complete')
            if key in manifest}


def validate_teacher_cache(config, dataset=None):
    """Compatibility entry point: read the cache header only, with no revalidation."""
    return read_cache_manifest(config.teacher_cache_dir)


def _target_path(directory, identity, record_id):
    if not isinstance(record_id, str) or len(record_id) != 64 or any(c not in '0123456789abcdef' for c in record_id):
        raise ValueError('Invalid prepared record_id')
    return Path(directory) / identity / record_id[:2] / f'{record_id}.safetensors'


class TeacherTargetReader:
    def __init__(self, directory, manifest=None):
        self.directory = Path(directory)
        self.manifest = manifest if manifest is not None else read_cache_manifest(self.directory)

    def __call__(self, record_id):
        from safetensors.torch import load_file
        legacy = self.manifest['format'] == LEGACY_FORMAT
        path = (self.directory / _relative_file(self.manifest['identity'], record_id) if legacy
                else _target_path(self.directory, self.manifest['identity'], record_id))
        try:
            return load_file(str(path), device='cpu')['action_states' if legacy else 'targets']
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(f'Teacher target missing for record {record_id}: {path}') from exc


def _load_teacher(config, device_index):
    import torch
    from safetensors.torch import load_file
    from src.interaction.model import load_full_model
    from src.sft1.data import WarmupCollator, load_processor, _processor_identity
    from ..sft1.config import WarmupConfig
    from ..sft1.model import WarmupModel

    torch.cuda.set_device(device_index)
    device = torch.device('cuda', device_index)
    root = Path(config.warmup_path)
    recipe = read_json(root / 'warmup_recipe.json')
    warmup_identity(root)
    metadata = read_json(root / 'interaction_config.json')
    if metadata.get('format') != INTERACTION_FORMAT or metadata.get('history_policy') != HISTORY_POLICY or metadata.get('kv_cache_layer') != config.kv_cache_layer:
        raise ValueError('Teacher must use the v3 KV-cache interaction architecture')
    warmup = WarmupConfig(**recipe['config'])
    warmup.model_path = str(root / 'backbone')
    warmup.attention_backend = config.attention_backend
    warmup.activation_checkpointing = False
    warmup.execution = 'incremental'
    warmup.min_image_pixels, warmup.max_image_pixels = config.min_image_pixels, config.max_image_pixels
    warmup.validate()
    full = load_full_model(warmup.model_path, warmup.attention_backend)
    teacher = WarmupModel(full.model, full.lm_head, full.config, warmup)
    teacher.interaction.load_state_dict(load_file(str(root / 'interaction.safetensors')), strict=True)
    teacher.warmup_adapter.load_state_dict(load_file(str(root / 'warmup_adapter.safetensors')), strict=True)
    visual = full.visual.requires_grad_(False).eval().to(device)
    teacher.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    del full
    processor = load_processor(warmup)
    collator = WarmupCollator(processor, teacher.model_config.to_dict(),
                             {'processor_identity': _processor_identity(processor)})
    return teacher, visual, collator, device


def _write_shard(config, records, spec, hidden_size, device_index):
    import torch
    from safetensors.torch import save_file
    components = None
    tick = time.monotonic()
    for number, record in enumerate(records, 1):
        path = _target_path(config.teacher_cache_dir, spec['identity'], record['record_id'])
        # Completed files were atomically published. No checksum/rescan on resume.
        if not path.is_file():
            if record['actions']:
                if components is None:
                    components = _load_teacher(config, device_index)
                targets = _extract_record(components, record)
            else:
                targets = torch.empty((0, hidden_size), dtype=torch.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            save_file({'targets': targets.contiguous()}, str(temporary),
                      metadata={'identity': spec['identity'], 'record_id': record['record_id']})
            temporary.replace(path)
        if time.monotonic() - tick >= config.prepare_log_seconds:
            print(json.dumps({'teacher_worker': device_index, 'processed': number, 'total': len(records)}), flush=True)
            tick = time.monotonic()


def prepare_teacher_cache(config, workers=None):
    # Fast path precedes dataset/model/CUDA loading. Never regenerate an existing
    # teacher merely because student weights, code or sampling settings changed.
    directory = Path(config.teacher_cache_dir)
    if (directory / 'manifest.json').is_file():
        manifest = read_cache_manifest(directory)
        print(f'Reusing fixed teacher targets: {directory} ({manifest["format"]}); no scan or recomputation.', flush=True)
        return manifest
    import torch
    from .data import Stage2Dataset
    from .config import validate_local_inputs
    from ..data import check_layout
    validate_local_inputs(config)
    dataset = Stage2Dataset(config.prepared_dir)
    check_layout(dataset.manifest, config)
    spec = teacher_spec(config, dataset.manifest)
    with _writer_lock(directory):
        if (directory / 'manifest.json').is_file():
            return read_cache_manifest(directory)
        # Duplicate prepared IDs share identical teacher trajectories and one tensor.
        records = list({record['record_id']: record for record in dataset.records}.values())
        visible = torch.cuda.device_count()
        requested = workers or visible
        if any(record['actions'] for record in records) and (not visible or requested > visible):
            raise RuntimeError(f'Teacher generation needs CUDA: requested {requested}, visible {visible}')
        workers = max(1, min(requested or 1, len(records)))
        hidden_size = read_json(Path(config.model_path) / 'config.json')['hidden_size']
        if workers == 1:
            _write_shard(config, records, spec, hidden_size, 0)
        else:
            context = multiprocessing.get_context('spawn')
            processes = [context.Process(target=_write_shard,
                         args=(config, records[i::workers], spec, hidden_size, i)) for i in range(workers)]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join()
                if any(process.exitcode != 0 for process in processes):
                    raise RuntimeError('Teacher worker failed; rerun the same command to resume partial targets')
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join()
        manifest = {**spec, 'complete': True, 'samples': len(dataset), 'unique_records': len(records),
                    'hidden_size': hidden_size}
        _atomic_json(directory / 'manifest.json', manifest)
        print(json.dumps({'teacher_complete': True, 'samples': len(dataset), 'identity': spec['identity']}), flush=True)
        return manifest
