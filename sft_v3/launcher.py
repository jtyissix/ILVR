"""Launch from prepared data, reusing teacher targets or creating a missing cache."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import PROJECT_ROOT


def configure_environment():
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    vendor = str(PROJECT_ROOT / 'transformers/src')
    os.environ['PYTHONPATH'] = os.pathsep.join(filter(None, [vendor, str(PROJECT_ROOT), os.environ.get('PYTHONPATH')]))
    # Imported processors/models must also use the vendored implementation in this process.
    sys.path.insert(0, vendor)


def ensure_subtask_index(config, Dataset):
    path = Path(config.subtask_index or Path(config.prepared_dir) / 'subtasks_v2.json')
    if path.is_file() or not config.subtask_fields:
        return
    from .sampling import build_subtask_index
    print(f'Building missing subtask index once: {path}; labels only, no image checks or preprocessing.',
          file=sys.stderr, flush=True)
    counts = build_subtask_index(Dataset(config.prepared_dir), config)
    print(json.dumps({'subtask_index': str(path), 'groups': counts}, ensure_ascii=False), file=sys.stderr, flush=True)


def main(stage, argv=None):
    if stage == 'sft1':
        from .sft1.config import WarmupConfig as Config, DEFAULT_CONFIG, validate_local_inputs
        from .sft1.data import WarmupDataset as Dataset
    else:
        from .sft2.config import Stage2Config as Config, DEFAULT_CONFIG, validate_local_inputs
        from .sft2.data import Stage2Dataset as Dataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument('--build-index', action='store_true', help='Read source subtask metadata once')
    commands.add_argument('--sampling-report', action='store_true', help='Print exact per-epoch quotas without a GPU')
    commands.add_argument('--prepare', action='store_true', help='Explicitly build prepared records')
    if stage == 'sft2':
        commands.add_argument('--prepare-teacher', action='store_true', help='Reuse or generate teacher targets, then exit')
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if config.gpu_ids is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, config.gpu_ids))
    configure_environment()
    if args.prepare or config.mode == 'prepare_only':
        module = __import__(f'sft_v3.{stage}.prepare', fromlist=['prepare'])
        module.prepare(config)
        return 0
    if args.build_index or args.sampling_report:
        from .sampling import build_subtask_index, SamplingPlan
        if args.sampling_report:
            ensure_subtask_index(config, Dataset)
        dataset = Dataset(config.prepared_dir)
        result = build_subtask_index(dataset, config) if args.build_index else SamplingPlan(dataset.records, config, dataset.manifest).report()
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return 0
    validate_local_inputs(config)
    from .data import check_layout
    from .metadata import read_json
    check_layout(read_json(Path(config.prepared_dir) / 'manifest.json'), config)
    if not getattr(args, 'prepare_teacher', False):
        ensure_subtask_index(config, Dataset)
    if stage == 'sft2':
        from .sft2.teacher import prepare_teacher_cache
        prepare_teacher_cache(config, workers=config.num_gpus)
        if args.prepare_teacher:
            return 0
    import torch
    visible = torch.cuda.device_count()
    requested = config.num_gpus or visible
    if not visible or requested > visible:
        raise RuntimeError(f'Training needs CUDA GPUs: requested {requested}, visible {visible}')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
               f'--nproc_per_node={requested}', '--module', f'sft_v3.{stage}.train',
               '--config', str(Path(args.config).resolve())]
    print(f'Launching {stage} v3 using prepared caches; no data scan or teacher preflight.', flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode
