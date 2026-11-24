"""Trust existing prepared records; inspect structural manifest fields only."""
from pathlib import Path
import json

from .metadata import read_json


class PreparedDataset:
    stage = None

    def __init__(self, directory, verify_checksum=False):
        directory = Path(directory)
        self.manifest = read_json(directory / 'manifest.json')
        from src.sft1.data import CACHE_VERSION as V1
        from src.sft2.data import CACHE_VERSION as V2
        version = V1 if self.stage == 'sft1_warmup' else V2
        if self.manifest.get('stage') != self.stage or self.manifest.get('version') != version:
            raise ValueError(f'Unsupported prepared layout for {self.stage}')
        with (directory / 'records.jsonl').open(encoding='utf-8') as handle:
            self.records = [json.loads(line) for line in handle if line.strip()]
        if not self.records:
            raise ValueError('Prepared dataset is empty')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index < -1:
            raise IndexError('Only -1 denotes a distributed dummy sample')
        return {**self.records[max(index, 0)], 'dummy': index == -1}


def check_layout(manifest, config):
    keys = ['interaction_tokens']
    if manifest.get('stage') == 'sft2_latent':
        keys += ['action_latents', 'visual_latents', 'pool_grid']
        from src.sft2.data import TOKENIZATION_POLICY
        from src.sft2.tokens import BOUNDARY_POLICY
        if manifest.get('boundary_policy') != BOUNDARY_POLICY or manifest.get('tokenization_policy') != TOKENIZATION_POLICY:
            raise ValueError('Unsupported prepared stage-II boundary/tokenization layout')
    for key in keys:
        if manifest.get(key) != getattr(config, key):
            raise ValueError(f'Prepared {key} differs from the configured model')
    if max(manifest.get('length_max', 0), manifest.get('teacher_length_max', 0)) > config.max_seq_length:
        raise ValueError('Prepared sequence length exceeds the configured limit')
    settings = manifest.get('process_settings')
    from src.sft1.data import processor_settings
    if settings != processor_settings(config):
        raise ValueError('Use the image pixel settings stored in the prepared manifest')
