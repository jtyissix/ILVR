"""Detached-history config chains and real Bash submission with mocked Slurm."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSIONS = (2, 3)
STAGES = ('sft1', 'sft2', 'sft3', 'sft2_reuse_sft1', 'sft3_reuse_sft1')
LAUNCHERS = {
    'launch.sh': ('sft1', 'sft2', 'sft3'),
    'launch_from_sft2.sh': ('sft2_reuse_sft1', 'sft3_reuse_sft1'),
}


def read_config(version, stage, *, fixed=True):
    directory = PROJECT_ROOT / f'configs/sft_v{version}'
    if fixed:
        directory /= 'fix'
    return json.loads((directory / f'{stage}.json').read_text(encoding='utf-8'))


@pytest.mark.parametrize('version', VERSIONS)
def test_config_chains_are_closed_and_preserve_existing_warmup(version):
    configs = {stage: read_config(version, stage) for stage in STAGES}
    first, second, third = (configs[f'sft{i}'] for i in (1, 2, 3))
    reused_second, reused_third = (configs[f'sft{i}_reuse_sft1'] for i in (2, 3))
    assert second['warmup_path'] == first['output_dir'] + '/export'
    assert third['stage2_path'] == second['output_dir'] + '/export'
    assert reused_second['warmup_path'] == read_config(version, 'sft2', fixed=False)['warmup_path']
    assert reused_third['stage2_path'] == reused_second['output_dir'] + '/export'
    assert third['prepared_dir'] == second['prepared_dir']
    assert reused_third['prepared_dir'] == reused_second['prepared_dir']
    for stage, config in configs.items():
        base_stage = stage.split('_')[0]
        suffix = '_reuse_sft1' if 'reuse_sft1' in stage else ''
        assert config['output_dir'] == f'outputs/{base_stage}_v{version}_detach{suffix}'
        assert config['resume'] is None
        assert config['mode'] == 'train' and config['max_steps'] is None
        if base_stage in ('sft1', 'sft2'):
            assert config['detach_history'] is True
        else:
            assert 'detach_history' not in config
        assert (PROJECT_ROOT / config['deepspeed']).is_file()
    for key in ('fusion_dim', 'fusion_heads', 'fusion_ffn_dim', 'interaction_tokens'):
        assert first[key] == second[key] == reused_second[key]
    assert first['adapter_slots'] == second['visual_latents']
    if version == 3:
        assert first['kv_cache_layer'] == second['kv_cache_layer'] == reused_second['kv_cache_layer']
    for key in ('action_latents', 'visual_latents', 'interaction_tokens',
                'min_image_pixels', 'max_image_pixels'):
        assert second[key] == third[key] == reused_second[key] == reused_third[key]


def test_all_new_outputs_are_distinct_and_cannot_overwrite_original_exports():
    outputs = [read_config(version, stage)['output_dir'] for version in VERSIONS for stage in STAGES]
    original_outputs = {read_config(version, stage, fixed=False)['output_dir']
                        for version in VERSIONS for stage in ('sft1', 'sft2', 'sft3')}
    assert len(outputs) == len(set(outputs))
    assert not set(outputs) & original_outputs
    for version in VERSIONS:
        warmup = read_config(version, 'sft2', fixed=False)['warmup_path']
        for output in outputs:
            assert warmup != output and not warmup.startswith(output + '/')


@pytest.mark.parametrize('version', VERSIONS)
@pytest.mark.parametrize('stage', STAGES)
def test_fixed_configs_preserve_training_recipe_except_intended_changes(version, stage):
    base = read_config(version, stage.split('_')[0], fixed=False)
    fixed = read_config(version, stage)
    allowed_changes = {'output_dir', 'warmup_path', 'stage2_path', 'resume', 'detach_history'}
    assert {key: value for key, value in fixed.items() if key not in allowed_changes} == {
        key: value for key, value in base.items() if key not in allowed_changes
    }


def sbatch_directives(script):
    return [shlex.split(line.removeprefix('#SBATCH'), comments=True)
            for line in script.splitlines() if line.startswith('#SBATCH')]


@pytest.mark.parametrize('version', VERSIONS)
@pytest.mark.parametrize('stage', STAGES)
def test_stage_scripts_use_matching_config_and_keep_cluster_resources(version, stage):
    directory = PROJECT_ROOT / f'scripts/v{version}'
    base_stage = stage.split('_')[0]
    original = (directory / base_stage).read_text(encoding='utf-8')
    fixed = (directory / 'fix' / stage).read_text(encoding='utf-8')
    presentation = {'-J', '-o', '-e', '--job-name', '--output', '--error'}
    resources = lambda content: [entry for entry in sbatch_directives(content)
                                 if entry[0].split('=')[0] not in presentation]
    assert resources(fixed) == resources(original)
    commands = [shlex.split(line) for line in fixed.splitlines() if line.startswith('python ')]
    assert len(commands) == 1
    command = commands[0]
    config_path = f'configs/sft_v{version}/fix/{stage}.json'
    assert command[-2:] == ['--config', config_path]
    assert (PROJECT_ROOT / config_path).is_file()
    if version == 3:
        assert command[:-2] == ['python', '-m', 'sft_v3.pipeline', base_stage]
    elif base_stage == 'sft3':
        assert command[:-2] == ['python', 'run_sft3.py']
    else:
        assert command[:-2] == ['python', '-m', f'sft_v2.{base_stage}.run']
    for prefix in ('source ', 'conda activate ', 'export HF_ENDPOINT=', 'cd '):
        assert [line for line in fixed.splitlines() if line.startswith(prefix)] == [
            line for line in original.splitlines() if line.startswith(prefix)
        ]


@pytest.fixture
def bash_environment():
    executable = os.environ.get('ILVR_TEST_BASH') or shutil.which('bash')
    if not executable or (os.name == 'nt' and 'system32' in executable.lower()):
        pytest.skip('Set ILVR_TEST_BASH to Git Bash to execute the submission tests on Windows')
    environment = dict(os.environ)
    if os.name == 'nt':
        environment['PATH'] = str(Path(executable).parent.parent / 'usr/bin') + os.pathsep + environment['PATH']
    return executable, environment


@pytest.mark.parametrize('version', VERSIONS)
def test_all_fixed_scripts_have_valid_bash_syntax(version, bash_environment):
    bash, environment = bash_environment
    directory = PROJECT_ROOT / f'scripts/v{version}/fix'
    for filename in (*STAGES, *LAUNCHERS):
        result = subprocess.run([bash, '-n', str(directory / filename)], env=environment,
                                capture_output=True, text=True, encoding='utf-8')
        assert result.returncode == 0, result.stderr


# The exported function intercepts every submission; no actual Slurm command runs.
MOCK_SUBMIT = r'''
sbatch() {
  local script="${@: -1}" stage
  stage="${script##*/}"
  [[ -f "$script" ]] || return 8
  printf '%s\n' "$*" >> "$ILVR_TEST_SUBMISSIONS"
  if [[ "$stage" == "$ILVR_TEST_FAIL" ]]; then return 9; fi
  case "$stage" in
    sft1) printf '101\n';;
    sft2|sft2_reuse_sft1) printf '102\n';;
    sft3|sft3_reuse_sft1) printf '103\n';;
    *) return 8;;
  esac
}
export -f sbatch
bash "$@"
'''


SUBMISSION_CASES = [
    (launcher, failed)
    for launcher, stages in LAUNCHERS.items()
    for failed in ('', *stages)
]


@pytest.mark.parametrize('version', VERSIONS)
@pytest.mark.parametrize('launcher,failed_stage', SUBMISSION_CASES)
def test_actual_bash_submission_dependencies_and_fail_fast(
        tmp_path, bash_environment, version, launcher, failed_stage):
    bash, environment = bash_environment
    log = tmp_path / 'submissions.txt'
    environment.update(ILVR_TEST_SUBMISSIONS=str(log), ILVR_TEST_FAIL=failed_stage)
    script = PROJECT_ROOT / f'scripts/v{version}/fix' / launcher
    result = subprocess.run([bash, '-c', MOCK_SUBMIT, '_', str(script)], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == (9 if failed_stage else 0), result.stderr
    stages = LAUNCHERS[launcher]
    submitted = stages[:stages.index(failed_stage) + 1] if failed_stage else stages
    submissions = [shlex.split(line) for line in log.read_text(encoding='utf-8').splitlines()]
    assert len(submissions) == len(submitted)
    for index, (command, stage) in enumerate(zip(submissions, submitted)):
        expected = ['--parsable']
        if index:
            previous_id = {'sft1': '101', 'sft2': '102', 'sft2_reuse_sft1': '102'}[submitted[index - 1]]
            expected.append(f'--dependency=afterok:{previous_id}')
        expected.append(stage)
        assert command == expected
    if failed_stage:
        assert 'All jobs submitted!' not in result.stdout
    else:
        assert 'Train2: 102' in result.stdout
        assert 'Train3: 103 (afterok:102)' in result.stdout
        assert ('Train1: 101' in result.stdout) == (launcher == 'launch.sh')


@pytest.mark.parametrize('version', VERSIONS)
@pytest.mark.parametrize('launcher', LAUNCHERS)
def test_launcher_rejects_arguments_before_any_submission(tmp_path, bash_environment, version, launcher):
    bash, environment = bash_environment
    log = tmp_path / 'unexpected-submissions.txt'
    environment.update(ILVR_TEST_SUBMISSIONS=str(log), ILVR_TEST_FAIL='')
    script = PROJECT_ROOT / f'scripts/v{version}/fix' / launcher
    result = subprocess.run([bash, '-c', MOCK_SUBMIT, '_', str(script), '--dry-run'], cwd=tmp_path,
                            env=environment, capture_output=True, text=True, encoding='utf-8')
    assert result.returncode == 2, result.stderr
    assert 'no arguments' in result.stderr
    assert not log.exists()
