"""Explicit first-time preparation using the unchanged prepared layout."""
from src.sft1.preprocessing import prepare_dataset


def prepare(config):
    return prepare_dataset(config)
