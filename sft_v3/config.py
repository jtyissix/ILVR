"""v3 architecture options; retain v2 subtask indices and frequencies verbatim."""
from pathlib import Path

from sft_v2.config import resolve_index, validate_sampling

PROJECT_ROOT = Path(__file__).resolve().parents[1]
__all__ = ['PROJECT_ROOT', 'resolve_index', 'validate_sampling', 'validate_kv_layer', 'interaction_kwargs']


def validate_kv_layer(config, num_layers=None):
    layer = config.kv_cache_layer
    if type(layer) is not int or layer < 1:
        raise ValueError('kv_cache_layer must be a positive 1-based decoder layer number')
    if num_layers is not None and layer > num_layers:
        raise ValueError(f'kv_cache_layer={layer} exceeds the {num_layers} decoder layers')
    return config


def interaction_kwargs(config, backbone, slots=None):
    """JSON-compatible architecture used for export and strict stage transfer."""
    get = backbone.get if isinstance(backbone, dict) else lambda key, default=None: getattr(backbone, key, default)
    hidden = get('hidden_size')
    query_heads = get('num_attention_heads')
    validate_kv_layer(config, get('num_hidden_layers'))
    return dict(hidden_size=hidden, dim=config.fusion_dim, heads=config.fusion_heads,
                ffn_dim=config.fusion_ffn_dim,
                slots=slots if slots is not None else config.visual_latents,
                interaction_tokens=config.interaction_tokens,
                query_heads=query_heads, kv_heads=get('num_key_value_heads', query_heads),
                head_dim=get('head_dim') or hidden // query_heads,
                mrope_section=list(get('rope_scaling')['mrope_section']))
