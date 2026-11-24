"""No-scan SFT3 startup and the actual Bash dependency submission scripts."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from sft_v3 import pipeline, stage3
from sft_v3.config import PROJECT_ROOT
from tests.test_sft_v3_startup import dump


def third_config(tmp_path):
    from src.sft2.checkpoint import FORMAT
    from src.sft2.data import CACHE_VERSION, TOKENIZATION_POLICY
    from src.sft2.tokens import BOUNDARY_POLICY
    from src.sft1.data import processor_settings
    config = stage3.Stage3Config(stage2_path=str(tmp_path / 'stage2'),
                                prepared_dir=str(tmp_path / 'prepared'),
                                output_dir=str(tmp_path / 'stage3')).resolve_paths()
    manifest = dict(stage='sft2_latent', version=CACHE_VERSION, samples=1,
                    records_sha256='existing-declared-hash', length_max=20,
                    action_latents=4, interaction_tokens=3, visual_latents=16,
                    tokenization_policy=TOKENIZATION_POLICY, boundary_policy=BOUNDARY_POLICY,
                    image_stats={'/missing/image.png': [1, 2]}, process_settings=processor_settings(config))
    dump(Path(config.prepared_dir) / 'manifest.json', manifest)
    dump(Path(config.prepared_dir) / 'records.jsonl', {})
    dump(Path(config.model_path) / 'config.json', {})
    dump(Path(config.stage2_path) / 'stage2_recipe.json', {
        'format': FORMAT, 'training_format': 'sft2-kv-cache-v3', 'export_id': 'fresh-stage2',
        'config': {'action_latents': 4, 'interaction_tokens': 3, 'visual_latents': 16}})
    return config


def test_stage3_fast_entry_reads_no_records_images_or_weight_hashes(tmp_path, monkeypatch):
    config = third_config(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail('Full preflight or data/content scan must not run')
    for target in ['src.sft3.prepare.prepare', 'src.sft3.prepare.read_preflight',
                   'src.sft3.checkpoint.source_fingerprint', 'src.sft3.data.file_hash',
                   'src.sft3.data.Stage3Dataset.validate']:
        monkeypatch.setattr(target, forbidden)
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path.name == 'records.jsonl' or path.suffix in ('.png', '.safetensors'):
            forbidden()
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    receipt = stage3.initialize(config)
    assert receipt['stage2_fingerprint'] == 'fresh-stage2'
    filename = tmp_path / 'third.json'
    dump(filename, config.to_dict())
    monkeypatch.setattr('torch.cuda.device_count', lambda: 4)
    calls = []
    monkeypatch.setattr(stage3.subprocess, 'run', lambda command, **kwargs:
                        calls.append(command) or SimpleNamespace(returncode=0))
    assert stage3.main(['--config', str(filename)]) == 0
    assert len(calls) == 1 and 'sft_v3.stage3_train' in calls[0]
    assert '--nproc_per_node=4' in calls[0]
    assert not (Path(config.output_dir) / 'preflight.json').exists()


def test_stage3_train_skips_legacy_preflight_and_reads_records_only_once(tmp_path, monkeypatch):
    from src.sft3.data import Stage3Dataset
    config = third_config(tmp_path)
    dump(Path(config.prepared_dir) / 'records.jsonl',
         dict(input_ids=[1], labels=[1], length=1, actions=[], segments=[], images=[]))
    def forbidden(*args, **kwargs):
        pytest.fail('No legacy preflight, data hash, image stat or content fingerprint')
    for target in ['src.sft3.prepare.prepare', 'src.sft3.prepare.read_preflight',
                   'src.sft3.checkpoint.source_fingerprint', 'src.sft3.data.file_hash',
                   'src.sft3.data.Stage3Dataset.validate']:
        monkeypatch.setattr(target, forbidden)
    calls = []
    def dataset(*args, **kwargs):
        calls.append(kwargs)
        return Stage3Dataset(*args, **kwargs)
    monkeypatch.setattr('src.sft3.data.Stage3Dataset', dataset)
    monkeypatch.setattr('src.sft3.data.load_processor', lambda config: None)
    monkeypatch.setattr('torch.cuda.is_available', lambda: False)
    from sft_v3.stage3_train import train
    with pytest.raises(RuntimeError, match='CUDA'):
        train(config)
    assert calls == [{'verify_checksum': False}]


def test_chain_checks_stage_paths_layer_and_architecture_without_loading_data(tmp_path):
    originals = [json.loads((PROJECT_ROOT / f'configs/sft_v3/sft{i}.json').read_text()) for i in (1, 2, 3)]
    filenames = [tmp_path / f'sft{i}.json' for i in (1, 2, 3)]
    for filename, content in zip(filenames, originals):
        dump(filename, content)
    pipeline.check_chain(filenames)
    for key, value, match in [('kv_cache_layer', 20, 'kv_cache_layer'),
                              ('warmup_path', 'outputs/wrong/export', 'warmup_path'),
                              ('fusion_dim', 2048, 'fusion_dim')]:
        changed = copy.deepcopy(originals[1])
        changed[key] = value
        dump(filenames[1], changed)
        with pytest.raises(ValueError, match=match):
            pipeline.check_chain(filenames)


@pytest.mark.parametrize('stage', ['sft1', 'sft2', 'sft3'])
def test_completion_requires_current_invocation_all_epochs_and_real_export(tmp_path, stage):
    config = SimpleNamespace(output_dir=str(tmp_path), epochs=2)
    export = tmp_path / 'export'
    completion = {'run_id': 'current', 'finished_all_epochs': True, 'epoch': 2, 'export': str(export)}
    dump(tmp_path / 'completion.json', completion)
    recipe_name = {'sft1': 'warmup_recipe.json', 'sft2': 'stage2_recipe.json', 'sft3': 'stage3_recipe.json'}[stage]
    dump(export / recipe_name, {'format': {'sft1': 'sft1-kv-cache-v3', 'sft3': 'sft3-relaxation-v1'}.get(stage),
                               'training_format': 'sft2-kv-cache-v3'})
    for filename in ['backbone/config.json', 'backbone/model.safetensors', 'interaction.safetensors',
                     'interaction_config.json', 'warmup_adapter.safetensors', 'auxiliary_decoder/config.json']:
        dump(export / filename, {})
    pipeline.verify_completion(config, stage, 'current')
    with pytest.raises(RuntimeError, match='this invocation'):
        pipeline.verify_completion(config, stage, 'old')
    dump(tmp_path / 'completion.json', dict(completion, finished_all_epochs=False))
    with pytest.raises(RuntimeError, match='finish all epochs'):
        pipeline.verify_completion(config, stage, 'current')


def test_stage_process_failure_does_not_accept_old_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'stage_config', lambda *args: SimpleNamespace(mode='train', max_steps=None))
    monkeypatch.setattr(pipeline.subprocess, 'run', lambda *a, **kw: SimpleNamespace(returncode=7))
    monkeypatch.setattr(pipeline, 'verify_completion', lambda *a: pytest.fail('Must propagate process failure'))
    assert pipeline.main(['sft1']) == 7


@pytest.fixture
def bash_environment():
    executable = os.environ.get('ILVR_TEST_BASH') or shutil.which('bash')
    if not executable or ('system32' in executable.lower() and os.name == 'nt'):
        pytest.skip('Set ILVR_TEST_BASH to Git Bash to test shell scripts on Windows')
    environment = dict(os.environ)
    if os.name == 'nt':
        environment['PATH'] = str(Path(executable).parent.parent / 'usr/bin') + os.pathsep + environment['PATH']
    return executable, environment


def test_shell_syntax_and_dry_run_from_another_directory(tmp_path, bash_environment):
    bash, environment = bash_environment
    scripts = PROJECT_ROOT / 'scripts/v3'
    for script in scripts.iterdir():
        result = subprocess.run([bash, '-n', str(script)], env=environment, capture_output=True, text=True, encoding='utf-8')
        assert result.returncode == 0, result.stderr
    result = subprocess.run([bash, str(scripts / 'launch.sh'), '--dry-run'], cwd=tmp_path, env=environment,
                            capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr
    assert result.stderr.count('sbatch ') == 3
    assert '--dependency=afterok:DRY_sft1' in result.stderr
    assert '--dependency=afterok:DRY_sft2' in result.stderr


@pytest.mark.parametrize('fail_stage', ['', 'sft2', 'sft3'])
def test_real_launch_with_mock_sbatch_success_and_submission_failure(tmp_path, bash_environment, fail_stage):
    bash, environment = bash_environment
    conda = tmp_path / 'conda.sh'
    conda.write_text('conda() { :; }\npython() { :; }\n', encoding='utf-8')
    log = tmp_path / 'submissions.txt'
    environment.update(ILVR_CONDA_SH=str(conda), ILVR_LOG_DIR=str(tmp_path / 'logs'),
                       ILVR_TEST_SUBMISSIONS=str(log), ILVR_TEST_FAIL=fail_stage)
    command = '''
sbatch() {
  local script="${@: -1}" stage
  stage="${script##*/}"
  printf '%s\n' "$*" >> "$ILVR_TEST_SUBMISSIONS"
  if [[ "$stage" == "$ILVR_TEST_FAIL" ]]; then return 9; fi
  case "$stage" in sft1) printf '101;cluster\n';; sft2) printf '102;cluster\n';; sft3) printf '103;cluster\n';; esac
}
export -f sbatch
bash "$1"
'''
    result = subprocess.run([bash, '-c', command, '_', str(PROJECT_ROOT / 'scripts/v3/launch.sh')],
                            cwd=tmp_path, env=environment, capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == (1 if fail_stage else 0), result.stderr
    submissions = log.read_text(encoding='utf-8').splitlines()
    assert len(submissions) == (2 if fail_stage == 'sft2' else 3)
    assert '--dependency=afterok:101' in submissions[1]
    if len(submissions) == 3:
        assert '--dependency=afterok:102' in submissions[2]
    assert 'SFT1 v3: 101' in result.stdout
    if fail_stage:
        assert 'already submitted' in result.stderr
