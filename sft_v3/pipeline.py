"""Run one dependency stage and require a fresh, fully completed export."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .config import PROJECT_ROOT
from .metadata import read_json


def stage_config(stage, filename):
    if stage == 'sft1':
        from .sft1.config import WarmupConfig as Config
    elif stage == 'sft2':
        from .sft2.config import Stage2Config as Config
    else:
        from .stage3 import Stage3Config as Config
    return Config.load(filename)


def check_chain(filenames):
    configs = [stage_config(stage, filename) for stage, filename in zip(('sft1', 'sft2', 'sft3'), filenames)]
    first, second, third = configs
    if Path(second.warmup_path) != Path(first.output_dir) / 'export':
        raise ValueError('SFT2 warmup_path must point to this SFT1 output_dir/export')
    if Path(third.stage2_path) != Path(second.output_dir) / 'export':
        raise ValueError('SFT3 stage2_path must point to this SFT2 output_dir/export')
    if third.prepared_dir != second.prepared_dir:
        raise ValueError('SFT3 prepared_dir must reuse the SFT2 prepared_dir')
    if len({config.output_dir for config in configs}) != 3:
        raise ValueError('Each stage requires a distinct output_dir')
    if first.kv_cache_layer != second.kv_cache_layer:
        raise ValueError('SFT1 and SFT2 kv_cache_layer must match for transfer')
    for key in ('fusion_dim', 'fusion_heads', 'fusion_ffn_dim', 'interaction_tokens'):
        if getattr(first, key) != getattr(second, key):
            raise ValueError(f'SFT1 and SFT2 {key} must match for transfer')
    if first.adapter_slots != second.visual_latents:
        raise ValueError('SFT1 adapter_slots must match SFT2 visual_latents')
    for key in ('action_latents', 'visual_latents', 'interaction_tokens'):
        if getattr(second, key) != getattr(third, key):
            raise ValueError(f'SFT2 and SFT3 {key} must match')
    for key in ('min_image_pixels', 'max_image_pixels'):
        if getattr(second, key) != getattr(third, key):
            raise ValueError(f'SFT2 and SFT3 {key} must match the reused prepared data')
    for config in configs:
        if config.mode != 'train' or config.max_steps is not None:
            raise ValueError('Dependency jobs require mode=train and max_steps=null')
        if not Path(config.deepspeed).is_file():
            raise FileNotFoundError(config.deepspeed)
    print('v3 config chain ready; no datasets, images, teacher tensors or model weights scanned.', flush=True)


def verify_completion(config, stage, run_id):
    output = Path(config.output_dir)
    completion = read_json(output / 'completion.json')
    if (completion.get('run_id') != run_id or completion.get('finished_all_epochs') is not True
            or completion.get('epoch') != config.epochs):
        raise RuntimeError(f'{stage} did not finish all epochs in this invocation; dependent stages must not run')
    export = output / 'export'
    if Path(completion.get('export', '')).resolve() != export.resolve():
        raise RuntimeError('Completion points to an unexpected export')
    recipe_name = {'sft1': 'warmup_recipe.json', 'sft2': 'stage2_recipe.json', 'sft3': 'stage3_recipe.json'}[stage]
    recipe = read_json(export / recipe_name)
    expected = {'sft1': 'sft1-kv-cache-v3', 'sft2': 'sft2-kv-cache-v3', 'sft3': 'sft3-relaxation-v1'}[stage]
    if recipe.get('training_format' if stage == 'sft2' else 'format') != expected:
        raise RuntimeError(f'{stage} export metadata is incomplete or incompatible')
    backbone = export / 'backbone'
    if not (backbone / 'config.json').is_file() or not any(backbone.glob('*.safetensors')):
        raise RuntimeError(f'{stage} backbone export is missing')
    required = {'sft1': ['interaction.safetensors', 'interaction_config.json', 'warmup_adapter.safetensors'],
                'sft2': ['interaction.safetensors', 'interaction_config.json', 'auxiliary_decoder/config.json'],
                'sft3': []}[stage]
    if any(not (export / name).is_file() for name in required):
        raise RuntimeError(f'{stage} component export is missing')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['sft1', 'sft2', 'sft3', 'check-chain'])
    parser.add_argument('--config')
    parser.add_argument('--configs', nargs=3)
    args = parser.parse_args(argv)
    if args.stage == 'check-chain':
        check_chain(args.configs or [PROJECT_ROOT / f'configs/sft_v3/sft{i}.json' for i in (1, 2, 3)])
        return 0
    filename = Path(args.config or PROJECT_ROOT / f'configs/sft_v3/{args.stage}.json').resolve()
    config = stage_config(args.stage, filename)
    if config.mode != 'train' or config.max_steps is not None:
        raise ValueError('The dependency pipeline requires mode=train and max_steps=null; use stage run directly for smoke/partial runs')
    run_id = uuid.uuid4().hex
    environment = dict(os.environ, ILVR_RUN_ID=run_id)
    module = 'sft_v3.stage3' if args.stage == 'sft3' else f'sft_v3.{args.stage}.run'
    result = subprocess.run([sys.executable, '-m', module, '--config', str(filename)],
                            cwd=PROJECT_ROOT, env=environment, check=False)
    if result.returncode:
        return result.returncode
    verify_completion(config, args.stage, run_id)
    print(f'{args.stage}: all epochs finished and export ready: {config.output_dir}/export', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
