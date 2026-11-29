from dataclasses import dataclass, field
from pathlib import Path

from src.sft1.config import WarmupConfig as BaseConfig
from ..config import PROJECT_ROOT, resolve_index, validate_sampling

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/sft_v2/sft1.json'


@dataclass
class WarmupConfig(BaseConfig):
    output_dir: str = 'outputs/sft1_v2'
    deepspeed: str = 'configs/sft_v2/zero2.json'
    image_branch_enabled: bool = False
    detach_history: bool = False
    subtask_frequencies: dict = field(default_factory=dict)
    subtask_fields: dict = field(default_factory=dict)
    subtask_index: str | None = None

    def validate(self):
        super().validate()
        return validate_sampling(self)

    def resolve_paths(self, root=PROJECT_ROOT):
        super().resolve_paths(root)
        return resolve_index(self, root)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        return super().load(path)


def validate_local_inputs(config):
    for path in (Path(config.model_path) / 'config.json', Path(config.deepspeed)):
        if not path.is_file():
            raise FileNotFoundError(path)
