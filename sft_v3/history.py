"""Read immutable cache chunks inside checkpoint replay, without prefix snapshots."""
import torch
from torch.utils.checkpoint import checkpoint

from .config import validate_kv_layer


def decoder_kv_kwargs(decoder, config):
    validate_kv_layer(config, len(decoder.layers))
    attn = decoder.layers[config.kv_cache_layer - 1].self_attn
    return dict(query_heads=attn.q_proj.out_features // attn.head_dim,
                kv_heads=attn.k_proj.out_features // attn.head_dim,
                head_dim=attn.head_dim, mrope_section=list(attn.rope_scaling['mrope_section']))


def cache_interaction(module, decoder, cache, batch, rows, before, latents, config, capture=False):
    """Read the causal prefix; optionally stop gradients through this KV read only."""
    if cache is None or not 1 <= config.kv_cache_layer <= len(cache):
        raise ValueError('Interaction requires the configured decoder layer cache')
    keys, values = cache[config.kv_cache_layer - 1]
    if config.detach_history:
        # Do not replace/detach the decoder's own cache. Only the interaction
        # receives detached views, including during activation checkpoint replay.
        keys = tuple(key.detach() for key in keys)
        values = tuple(value.detach() for value in values)
    count = len(keys)
    if not count or len(values) != count or sum(k.shape[2] for k in keys) != before:
        raise ValueError('Interaction cache must cover exactly the computed causal prefix')
    rows = torch.as_tensor(rows, dtype=torch.long, device=latents.device)
    mask = batch['attention_mask'][:, :before].index_select(0, rows).bool()
    positions = batch['position_ids'][:, :, before:before + module.interaction_tokens].index_select(1, rows)
    cos, sin = decoder.rotary_emb(latents, positions)
    backend = config.attention_backend

    def run(z, selected_rows, valid, c, s, *pieces):
        # Selection and concatenation are INSIDE the checkpoint, not its inputs.
        k = torch.cat([piece.index_select(0, selected_rows) for piece in pieces[:count]], dim=2)
        v = torch.cat([piece.index_select(0, selected_rows) for piece in pieces[count:]], dim=2)
        return module(z, k, v, valid, c, s, backend)

    args = (latents, rows, mask, cos, sin, *keys, *values)
    if config.activation_checkpointing and torch.is_grad_enabled():
        result = checkpoint(run, *args, use_reentrant=False)
    else:
        result = run(*args)
    snapshots = []
    if capture:
        k, v = torch.cat(keys, dim=2), torch.cat(values, dim=2)
        snapshots = [(k[row, :, mask[j]], v[row, :, mask[j]]) for j, row in enumerate(rows)]
    return result, snapshots
