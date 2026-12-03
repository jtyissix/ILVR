from dataclasses import dataclass, field
from pathlib import Path

from src.sft2.config import Stage2Config as BaseConfig
from src.sft2_offload.config import configure_deepspeed as configure_deepspeed
from ..config import PROJECT_ROOT, resolve_index, validate_sampling
from ..metadata import read_json, INTERACTION_FORMAT, HISTORY_POLICY, warmup_identity

DEFAULT_CONFIG = PROJECT_ROOT / 'configs/sft_v2/sft2.json'


@dataclass
class Stage2Config(BaseConfig):
    warmup_path: str = 'outputs/sft1_v2/export'
    output_dir: str = 'outputs/sft2_v2'
    deepspeed: str = 'configs/sft_v2/zero2_offload.json'
    image_branch_enabled: bool = False
    detach_history: bool = False
    skip_nonfinite_gradients: bool = False
    subtask_frequencies: dict = field(default_factory=dict)
    subtask_fields: dict = field(default_factory=dict)
    subtask_index: str | None = None

    def validate(self):
        super().validate()
        if not isinstance(self.skip_nonfinite_gradients, bool):
            raise ValueError('skip_nonfinite_gradients must be boolean')
        return validate_sampling(self)

    def resolve_paths(self, root=PROJECT_ROOT):
        if self.teacher_cache_dir is None:
            prepared = Path(self.prepared_dir)
            if not prepared.is_absolute():
                prepared = Path(root) / prepared
            # Prefer the original cache; also preserve already-generated v2 targets.
            old, newer = prepared / 'teacher', prepared / 'teacher_v2'
            self.teacher_cache_dir = str(newer if not (old / 'manifest.json').is_file()
                                         and (newer / 'manifest.json').is_file() else old)
        super().resolve_paths(root)
        return resolve_index(self, root)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        return super().load(path)


def interaction_kwargs(config, hidden_size):
    return dict(hidden_size=hidden_size, dim=config.fusion_dim, heads=config.fusion_heads,
                ffn_dim=config.fusion_ffn_dim, slots=config.visual_latents,
                interaction_tokens=config.interaction_tokens)


def validate_local_inputs(config):
    root = Path(config.warmup_path)
    for name in ('backbone/config.json', 'interaction.safetensors', 'interaction_config.json',
                 'warmup_recipe.json', 'warmup_adapter.safetensors', 'warmup_adapter_config.json'):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    if not Path(config.deepspeed).is_file():
        raise FileNotFoundError(config.deepspeed)
    metadata = read_json(root / 'interaction_config.json')
    backbone = read_json(root / 'backbone/config.json')
    if (metadata.get('format') != INTERACTION_FORMAT or metadata.get('history_policy') != HISTORY_POLICY
            or metadata.get('kwargs') != interaction_kwargs(config, backbone['hidden_size'])):
        raise ValueError('SFT2 v2 requires a matching SFT1 v2 interaction export')
    warmup_identity(root)
