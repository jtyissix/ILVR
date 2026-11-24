from collections import Counter
import copy
import json
from types import SimpleNamespace

import pytest

from sft_v2.sampling import SamplingPlan, build_subtask_index, read_subtasks, source_subtask, UNKNOWN
from sft_v2.sft1.config import WarmupConfig
from sft_v2.sft2.config import Stage2Config


def records():
    return [dict(source=s, subtask=t, segments=[], length=i + 1, source_line=i + 1)
            for i, (s, t) in enumerate([('a', 'x')] * 4 + [('a', 'y')] * 2 + [('b', 'z')] * 4)]


def recipe(tmp_path, **kwargs):
    values = dict(prepared_dir=str(tmp_path), subtask_index=None,
                  subtask_frequencies={}, subtask_fields={})
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_natural_sampling_visits_every_record_once(tmp_path):
    plan = SamplingPlan(records(), recipe(tmp_path))
    assert sorted(plan.indices(42, 0)) == list(range(10))
    assert plan.indices(42, 0) != plan.indices(42, 1)


def test_frequencies_subsample_and_repeat_random_cycles(tmp_path):
    config = recipe(tmp_path, subtask_frequencies={'a': {'x': .5, 'y': 2.5}, 'b': {'z': 0}})
    plan = SamplingPlan(records(), config)
    sampled = plan.indices(42, 0)
    counts = Counter((records()[i]['source'], records()[i]['subtask']) for i in sampled)
    assert counts == {('a', 'x'): 2, ('a', 'y'): 5}
    assert len(set(i for i in sampled if i < 4)) == 2
    assert sorted(sampled.count(i) for i in (4, 5)) == [2, 3]
    assert plan.indices(42, 0) == sampled
    assert len({tuple(sorted(i for i in plan.indices(42, e) if i < 4)) for e in range(10)}) > 1
    assert plan.report()['epoch_samples'] == 7


def test_omitted_frequencies_default_to_one_and_round_per_group(tmp_path):
    plan = SamplingPlan(records(), recipe(tmp_path, subtask_frequencies={'a': {'x': .125}}))
    assert plan.quotas == {('a', 'x'): 1, ('a', 'y'): 2, ('b', 'z'): 4}
    assert plan.size == 7
    with pytest.raises(ValueError, match='zero'):
        SamplingPlan(records(), recipe(tmp_path, subtask_frequencies={
            'a': {'x': 0, 'y': 0}, 'b': {'z': 0}}))


def test_ddp_partitions_same_global_draws_and_resume_exactly(tmp_path):
    plan = SamplingPlan(records(), recipe(tmp_path, subtask_frequencies={
        'a': {'x': 2.5, 'y': 1.5}, 'b': {'z': 3}}))
    samplers = [plan.sampler(2, 2, 3, rank, 17, 2) for rank in range(3)]
    flattened = [index for sampler in samplers for batch in sampler for index in batch]
    assert Counter(i for i in flattened if i != -1) == Counter(plan.indices(17, 2))
    assert flattened.count(-1) == 11
    for rank, sampler in enumerate(samplers):
        resumed = plan.sampler(2, 2, 3, rank, 17, 2, start_window=1)
        assert list(resumed) == list(sampler)[2:]


def test_metadata_index_joins_source_lines_without_changing_prepared(tmp_path):
    source = tmp_path / 'source.jsonl'
    source.write_text('\n'.join([json.dumps({'meta': {'task': 'x'}}), '',
                                  json.dumps({'meta': {'task': 'y'}})]), encoding='utf-8')
    rows = [dict(source='a', source_line=3), dict(source='a', source_line=1)]
    original = copy.deepcopy(rows)
    dataset = SimpleNamespace(records=rows, manifest={'records_sha256': 'old-records-hash'})
    config = recipe(tmp_path, subtask_fields={'a': 'meta.task'})
    config.sources = [dict(name='a', path=str(source))]
    build_subtask_index(dataset, config)
    assert rows == original
    source.unlink()  # Training has no dependency on the raw source after indexing.
    assert read_subtasks(rows, config, dataset.manifest) == ['y', 'x']
    with pytest.raises(ValueError, match='another prepared'):
        read_subtasks(rows, config, {'records_sha256': 'different'})


def test_missing_labels_remain_unknown_and_typo_is_an_error(tmp_path):
    rows = records()
    rows[0].pop('subtask')
    plan = SamplingPlan(rows, recipe(tmp_path))
    assert len(plan.groups['a', UNKNOWN]) == 1
    with pytest.raises(ValueError, match='Unknown a subtask'):
        SamplingPlan(rows, recipe(tmp_path, subtask_frequencies={'a': {'typo': 1}}))


@pytest.mark.parametrize('Config', [WarmupConfig, Stage2Config])
def test_default_labels_join_rewritten_metadata_and_keep_every_prepared_record(tmp_path, Config):
    config = Config.load()
    assert sum(len(tasks) for tasks in config.subtask_frequencies.values()) == 12
    # JSON frequencies are user-editable; this fixture tests unit-frequency coverage.
    config.subtask_frequencies = {source: dict.fromkeys(tasks, 1)
                                  for source, tasks in config.subtask_frequencies.items()}
    config.prepared_dir = str(tmp_path)
    config.subtask_index = None
    rows, expected = [], []
    for source in config.sources:
        name = source['name']
        source['path'] = str(tmp_path / f'{name}.jsonl')
        examples = []
        for task in config.subtask_frequencies[name]:
            if name == 'comt':
                example = {'image_input': [f'images_comt/{task}/question.png']}
            elif name == 'refocus':
                example = {'source': task}
            elif name == 'visual_cot':
                example = {'preprocess': {'source_file': 'cot_with_detailed_reasoning_steps/gqa_cot_train.jsonl'}}
            else:
                example = {'preprocess': {'subset': task}}
            examples.append(json.dumps(example))
            rows.append(dict(source=name, source_line=len(examples), segments=[], length=10))
            expected.append(task)
        with open(source['path'], 'w', encoding='utf-8') as handle:
            handle.write('\n'.join(examples))
    dataset = SimpleNamespace(records=rows, manifest={'records_sha256': 'unchanged'})
    original = copy.deepcopy(rows)
    build_subtask_index(dataset, config)
    assert rows == original
    plan = SamplingPlan(rows, config, dataset.manifest)
    assert plan.labels == expected
    assert sorted(plan.indices(42, 0)) == list(range(12))


def test_source_label_normalization_preserves_unknowns_and_custom_fields():
    assert source_subtask({'type': 'selection', 'image_input': 'images/deletion/q.png'}, 'comt', 'type') == 'selection'
    assert source_subtask({'type': 'default', 'image_input': {'path': r'images\update\q.png'}}, 'comt', 'type') == 'update'
    assert source_subtask({'image_input': ['images/update/q.png', 'images/deletion/q.png']}, 'comt', 'type') == UNKNOWN
    assert source_subtask({'preprocess': {'source_file': 'gqa_cot_train.jsonl'}},
                          'visual_cot', 'preprocess.source_file') == 'gqa'
    assert source_subtask({'meta': {'task': 'my_task'}}, 'visual_cot', 'meta.task') == 'my_task'


@pytest.mark.parametrize('Config', [WarmupConfig, Stage2Config])
@pytest.mark.parametrize('changes', [dict(image_branch_enabled=True),
    dict(subtask_frequencies={'comt': {'foo': -1}}),
    dict(subtask_frequencies={'comt': {'foo': float('nan')}}),
    dict(subtask_frequencies={'comt': {'foo': True}}),
    dict(subtask_frequencies={'comt': 1}),
    dict(subtask_frequencies={'missing_source': {'foo': 1}})])
def test_invalid_configuration_fails_without_touching_data(Config, changes):
    with pytest.raises(ValueError):
        Config(**changes).validate()
