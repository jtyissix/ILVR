from src.sft1.data import WarmupCollator, load_processor
from ..data import PreparedDataset

__all__ = ['WarmupDataset', 'WarmupCollator', 'load_processor']


class WarmupDataset(PreparedDataset):
    stage = 'sft1_warmup'
