"""Shared sampling options; the original stage configs still validate training knobs."""
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validate_sampling(config):
    if not isinstance(config.detach_history, bool):
        raise ValueError("detach_history must be boolean")
    if config.image_branch_enabled is not False:
        raise ValueError("sft_v2 removes the original-image branch; image_branch_enabled must be false")
    sources = {source['name'] for source in config.sources}
    for name in ('subtask_frequencies', 'subtask_fields'):
        value = getattr(config, name)
        if not isinstance(value, dict) or set(value) - sources:
            raise ValueError(f"{name} must map configured source names")
    for frequencies in config.subtask_frequencies.values():
        if not isinstance(frequencies, dict):
            raise ValueError("Each source's subtask_frequencies must be a JSON object")
        if any(not isinstance(k, str) or not k or isinstance(v, bool)
               or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
               for k, v in frequencies.items()):
            raise ValueError("Subtask frequencies require nonempty names and finite nonnegative numbers")
    if any(not isinstance(value, str) or not value.strip() for value in config.subtask_fields.values()):
        raise ValueError("subtask_fields values must be dotted field paths")
    if config.subtask_index is not None and (not isinstance(config.subtask_index, str) or not config.subtask_index):
        raise ValueError("subtask_index must be null or a path")
    return config


def resolve_index(config, root):
    path = Path(config.subtask_index) if config.subtask_index else Path(config.prepared_dir) / 'subtasks_v2.json'
    config.subtask_index = str((Path(root) / path).resolve() if not path.is_absolute() else path.resolve())
    return config
