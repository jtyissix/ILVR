"""Explicit first-time preparation using the unchanged prepared layout."""
from src.sft2.preprocessing import prepare_dataset


def prepare(config):
    return prepare_dataset(config)
