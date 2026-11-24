"""Small metadata identities only: no dataset, image or tensor checksum passes."""
import json
import os
from pathlib import Path

from src.interaction.data import stable_hash, json_write

INTERACTION_FORMAT = 'sft1-interaction-full-history-v2'
HISTORY_POLICY = 'all_valid_decoder_states_before_interaction_v1'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checkpoint_identity(path, cache_file=None):
    root = Path(path)
    weights = sorted([*root.glob('*.safetensors'), *root.glob('*.bin')])
    return stable_hash({'config': read_json(root / 'config.json'),
                        'weights': {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in weights}})


def warmup_identity(path, cache_file=None):
    recipe = read_json(Path(path) / 'warmup_recipe.json')
    if recipe.get('format') != 'sft1-full-history-v2' or not recipe.get('export_id'):
        raise ValueError('Expected an SFT1 v2 export with export_id; legacy teacher targets are incompatible')
    return recipe['export_id']


def initialize_run(config):
    output = Path(config.output_dir)
    if (output / 'checkpoints/latest').exists() and config.resume is None:
        raise ValueError('output_dir already has checkpoints; set resume or use a new output_dir')
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get('RANK', '0')) == 0:
        json_write(output / 'train_config.json', config.to_dict())
    if hasattr(config, 'warmup_path'):
        return {'warmup_fingerprint': warmup_identity(config.warmup_path)}
    return {'initial_backbone_fingerprint': checkpoint_identity(config.model_path)}


def dataset_identity(dataset, config, subtasks=None):
    from .sampling import read_subtasks
    if subtasks is None:
        subtasks = read_subtasks(dataset.records, config, dataset.manifest)
    keys = ('stage', 'version', 'records_sha256', 'samples', 'interaction_tokens', 'action_latents',
            'visual_latents', 'pool_grid', 'boundary_policy', 'tokenization_policy', 'processor_identity')
    metadata = {key: dataset.manifest.get(key) for key in keys}
    return stable_hash({'manifest': metadata, 'subtasks': subtasks, 'history': HISTORY_POLICY})
