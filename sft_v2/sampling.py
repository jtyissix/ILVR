"""Per-subtask epoch frequencies over unchanged prepared record indices."""
from collections import Counter, defaultdict
import math
from pathlib import Path
import random

from src.interaction.distributed import GlobalBatchSampler
from src.interaction.data import json_write
from .metadata import read_json

INDEX_FORMAT = 'sft-v2-subtasks-v1'
UNKNOWN = '__unknown__'


def _label(value):
    return str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip() else UNKNOWN


def source_subtask(sample, source, field):
    """Match the labels used by the existing rewrite pipelines; no image I/O."""
    from src.sft1.data import _field
    value = _label(_field(sample, field))
    if source == 'comt' and field == 'type' and value in (UNKNOWN, 'default'):
        # CoMT's rewriter falls back to the original question-image directory.
        def strings(item):
            if isinstance(item, str):
                yield item
            elif isinstance(item, list):
                for child in item:
                    yield from strings(child)
            elif isinstance(item, dict):
                for child in item.values():
                    yield from strings(child)
        categories = set()
        for path in strings(sample.get('image_input')):
            categories.update(set(path.replace('\\', '/').lower().split('/')) &
                              {'creation', 'deletion', 'selection', 'update'})
        return next(iter(categories)) if len(categories) == 1 else UNKNOWN
    if source == 'visual_cot' and field == 'preprocess.source_file':
        # The configured detailed pipeline reads only gqa_cot_train.jsonl.
        if value.replace('\\', '/').rsplit('/', 1)[-1] == 'gqa_cot_train.jsonl':
            return 'gqa'
    return value


def read_subtasks(records, config, manifest=None):
    path = Path(config.subtask_index or Path(config.prepared_dir) / 'subtasks_v2.json')
    if path.is_file():
        index = read_json(path)
        manifest = manifest or read_json(Path(config.prepared_dir) / 'manifest.json')
        if (index.get('format') != INDEX_FORMAT or index.get('records_sha256') != manifest['records_sha256']
                or index.get('fields') != config.subtask_fields or len(index.get('subtasks', [])) != len(records)):
            raise ValueError('Subtask index belongs to another prepared cache/field mapping; run --build-index')
        return [_label(value) for value in index['subtasks']]
    labels = [_label(record.get('subtask')) for record in records]
    needs_labels = any(any(name != UNKNOWN for name in frequencies)
                       for frequencies in config.subtask_frequencies.values())
    if needs_labels and not any(label != UNKNOWN for label in labels):
        raise FileNotFoundError(f'Subtask index required: {path}; configure subtask_fields and run --build-index')
    return labels


def build_subtask_index(dataset, config):
    """Read only label metadata, joining on the original source line (not row ID)."""
    from src.sft1.data import _iter_rows
    labels = [_label(record.get('subtask')) for record in dataset.records]
    pending = defaultdict(lambda: defaultdict(list))
    for index, record in enumerate(dataset.records):
        if labels[index] == UNKNOWN and record['source'] in config.subtask_fields:
            pending[record['source']][record['source_line']].append(index)
    for source in config.sources:
        wanted = pending.get(source['name'])
        if not wanted:
            continue
        field = config.subtask_fields[source['name']]
        for line, sample in _iter_rows(source):
            for index in wanted.pop(line, []):
                labels[index] = source_subtask(sample, source['name'], field)
            if not wanted:
                break
        if wanted:
            raise ValueError(f"Source {source['name']} has no rows for prepared lines {list(wanted)[:5]}")
    counts = Counter((record['source'], label) for record, label in zip(dataset.records, labels))
    payload = {'format': INDEX_FORMAT, 'records_sha256': dataset.manifest['records_sha256'],
               'fields': config.subtask_fields, 'subtasks': labels,
               'counts': [{'source': s, 'subtask': t, 'samples': n} for (s, t), n in sorted(counts.items())]}
    path = Path(config.subtask_index or Path(config.prepared_dir) / 'subtasks_v2.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    json_write(temporary, payload)
    temporary.replace(path)
    return payload['counts']


class SamplingPlan:
    def __init__(self, records, config, manifest=None):
        self.records = records
        self.groups = defaultdict(list)
        self.labels = read_subtasks(records, config, manifest)
        for index, (record, label) in enumerate(zip(records, self.labels)):
            self.groups[record['source'], label].append(index)
        sources = {source for source, _ in self.groups}
        self.frequencies = {}
        for source, frequencies in config.subtask_frequencies.items():
            if source not in sources:
                raise ValueError(f'Unknown prepared source: {source}')
            for subtask in frequencies:
                if (source, subtask) not in self.groups:
                    raise ValueError(f'Unknown {source} subtask: {subtask}')
        self.quotas = {}
        for key, indices in self.groups.items():
            frequency = config.subtask_frequencies.get(key[0], {}).get(key[1], 1.0)
            if isinstance(frequency, bool) or not isinstance(frequency, (int, float)) or not math.isfinite(frequency) or frequency < 0:
                raise ValueError('Subtask frequencies must be finite and nonnegative')
            count = len(indices) * frequency
            if not math.isfinite(count):
                raise ValueError(f'Subtask frequency is too large: {key}')
            self.frequencies[key] = frequency
            self.quotas[key] = math.floor(count + 0.5)
        self.size = sum(self.quotas.values())
        if not self.size:
            raise ValueError('Subtask frequencies select zero samples for this epoch')

    def indices(self, seed, epoch):
        rng = random.Random(seed + epoch)
        result = []
        for key, quota in sorted(self.quotas.items()):
            pool = self.groups[key].copy()
            remaining = quota
            while remaining:
                rng.shuffle(pool)
                take = min(remaining, len(pool))
                result.extend(pool[:take])
                remaining -= take
        rng.shuffle(result)
        return result

    def sampler(self, micro_batch, accumulation, world_size=1, rank_id=0, seed=42, epoch=0, start_window=0):
        indices = self.indices(seed, epoch)
        sampler = GlobalBatchSampler([self.records[i] for i in indices], micro_batch, accumulation,
                                     world_size, rank_id, seed, epoch, start_window)
        sampler.windows = [[indices[i] for i in window] for window in sampler.windows]
        return sampler

    def report(self):
        return {'epoch_samples': self.size, 'groups': [
            {'source': key[0], 'subtask': key[1], 'available': len(self.groups[key]),
             'frequency': self.frequencies[key], 'sampled': count,
             'effective_frequency': count / len(self.groups[key])}
            for key, count in sorted(self.quotas.items())]}
