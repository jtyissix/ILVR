"""Fast v3 SFT3 entry: metadata checks only, using the original relaxation model."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from src.sft3.config import Stage3Config as BaseConfig, validate_local_inputs
from .config import PROJECT_ROOT
from .metadata import read_json

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/sft_v3/sft3.json'


@dataclass
class Stage3Config(BaseConfig):
    stage2_path: str = 'outputs/sft2_v3/export'
    output_dir: str = 'outputs/sft3_v3'
    deepspeed: str = 'configs/sft_v3/zero2.json'

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        return super().load(path)


def initialize(config):
    """No record/image/weight-content scan and no legacy preflight receipt."""
    from src.interaction.data import json_write, stable_hash
    from src.sft1.data import processor_settings
    from src.sft2.data import CACHE_VERSION, TOKENIZATION_POLICY
    from src.sft2.tokens import BOUNDARY_POLICY
    validate_local_inputs(config)
    output = Path(config.output_dir)
    if (output / 'checkpoints/latest').exists() and config.resume is None:
        raise ValueError('output_dir already has checkpoints; set resume or use a new output_dir')
    manifest = read_json(Path(config.prepared_dir) / 'manifest.json')
    if (manifest.get('stage') != 'sft2_latent' or manifest.get('version') != CACHE_VERSION
            or manifest.get('tokenization_policy') != TOKENIZATION_POLICY
            or manifest.get('boundary_policy') != BOUNDARY_POLICY):
        raise ValueError('SFT3 requires the existing stage-II prepared sequence layout')
    for key in ('action_latents', 'interaction_tokens', 'visual_latents'):
        if manifest.get(key) != getattr(config, key):
            raise ValueError(f'Prepared {key} differs from SFT3 configuration')
    if manifest.get('process_settings') != processor_settings(config):
        raise ValueError('Use image pixel settings from the prepared manifest')
    if manifest.get('length_max', 0) > config.max_seq_length:
        raise ValueError('Prepared sequence length exceeds the configured limit')
    recipe = read_json(Path(config.stage2_path) / 'stage2_recipe.json')
    if recipe.get('training_format') != 'sft2-kv-cache-v3' or not recipe.get('export_id'):
        raise ValueError('The v3 fast SFT3 entry requires a completed SFT2 v3 export')
    output.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get('RANK', '0')) == 0:
        json_write(output / 'train_config.json', config.to_dict())
    return {'dataset_hash': stable_hash(manifest), 'stage2_fingerprint': recipe['export_id']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    config = Stage3Config.load(args.config)
    if config.gpu_ids is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, config.gpu_ids))
    from .launcher import configure_environment
    configure_environment()
    initialize(config)
    if config.mode == 'prepare_only':
        return 0
    import torch
    visible = torch.cuda.device_count()
    requested = config.num_gpus or visible
    if not visible or requested > visible:
        raise RuntimeError(f'SFT3 requires CUDA GPUs: requested {requested}, visible {visible}')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc_per_node={requested}', '--module', 'sft_v3.stage3_train',
               '--config', str(Path(args.config).resolve())]
    print('Launching SFT3 v3 with existing prepared data; no full preflight or content hashes.', flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
