"""Helper queries attend directly to the decoder's post-mRoPE K and raw V."""
import torch
from torch import nn
from torch.nn import functional as F

from src.interaction.execution import rotate_half
from src.interaction.fusion import RMSNorm, SwiGLU
from src.sft1.modules import _Attention, _check_dimensions, _positive_integer, WarmupImageAdapter

__all__ = ['InteractionCore', 'WarmupImageAdapter']


class CacheAttention(nn.Module):
    """Learn Q/output only. Cached K/V retain their original GQA head layout."""
    def __init__(self, dim, query_heads, kv_heads, head_dim, mrope_section):
        super().__init__()
        for name, value in [('query_heads', query_heads), ('kv_heads', kv_heads), ('head_dim', head_dim)]:
            _positive_integer(name, value)
        if query_heads % kv_heads or sum(mrope_section) * 2 != head_dim:
            raise ValueError('Incompatible GQA heads or mRoPE sections')
        self.query_heads, self.kv_heads, self.head_dim = query_heads, kv_heads, head_dim
        self.mrope_section = list(mrope_section)
        self.q = nn.Linear(dim, query_heads * head_dim, bias=False)
        self.out = nn.Linear(query_heads * head_dim, dim, bias=False)

    def forward(self, query, keys, values, valid, cos, sin, backend):
        n, length, _ = query.shape
        if keys.shape != values.shape or keys.shape != (n, self.kv_heads, valid.shape[1], self.head_dim):
            raise ValueError('Cache K/V must match [events, kv_heads, prefix, head_dim]')
        q = self.q(query).view(n, length, self.query_heads, self.head_dim).transpose(1, 2)
        # The cache key is ALREADY rotated; rotate only Q, at each b token's position.
        sections = self.mrope_section * 2
        cos = torch.cat([part[i % 3] for i, part in enumerate(cos.split(sections, dim=-1))], -1).unsqueeze(1)
        sin = torch.cat([part[i % 3] for i, part in enumerate(sin.split(sections, dim=-1))], -1).unsqueeze(1)
        q = q * cos + rotate_half(q) * sin
        keys = keys.masked_fill(~valid[:, None, :, None], 0)
        values = values.masked_fill(~valid[:, None, :, None], 0)
        output = q * 0 + keys[:, :, :0].sum() + values[:, :, :0].sum()
        active = valid.any(-1).nonzero(as_tuple=True)[0]
        if active.numel():
            q, k, v, mask = q[active], keys[active], values[active], valid[active]
            if backend == 'flash_attention_2':
                from flash_attn import flash_attn_varlen_func
                flat_indices = mask.flatten().nonzero(as_tuple=True)[0]
                k_flat = k.transpose(1, 2).reshape(-1, self.kv_heads, self.head_dim)[flat_indices]
                v_flat = v.transpose(1, 2).reshape(-1, self.kv_heads, self.head_dim)[flat_indices]
                lengths = mask.sum(-1, dtype=torch.int32)
                cu_k = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
                cu_q = torch.arange(len(active) + 1, device=q.device, dtype=torch.int32) * length
                result = flash_attn_varlen_func(
                    q.transpose(1, 2).reshape(-1, self.query_heads, self.head_dim), k_flat, v_flat,
                    cu_q, cu_k, length, int(lengths.max()), dropout_p=0.0, causal=False)
                result = result.reshape(len(active), length, self.query_heads, self.head_dim).transpose(1, 2)
            elif backend == 'sdpa':
                # All keys precede the entire b block; a triangular Q/K mask is wrong here.
                result = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask[:, None, None, :], dropout_p=0.0, enable_gqa=True)
            else:
                raise ValueError(f'Unsupported cache attention backend: {backend}')
            output = output.index_copy(0, active, result)
        return self.out(output.transpose(1, 2).reshape(n, length, -1))


class InteractionCore(nn.Module):
    def __init__(self, hidden_size, query_heads, kv_heads, head_dim, mrope_section,
                 dim=1024, heads=8, ffn_dim=4096, slots=16, interaction_tokens=3):
        super().__init__()
        _check_dimensions(hidden_size, dim, heads, ffn_dim)
        _positive_integer('slots', slots)
        _positive_integer('interaction_tokens', interaction_tokens)
        self.hidden_size, self.dim = hidden_size, dim
        self.slots, self.interaction_tokens = slots, interaction_tokens
        self.visual_projection = nn.Linear(hidden_size, dim, bias=False)
        nn.init.xavier_uniform_(self.visual_projection.weight)
        self.query_mlp = nn.Sequential(nn.Linear(slots * dim, dim), nn.SiLU(),
                                       nn.Linear(dim, interaction_tokens * dim))
        for layer in self.query_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.kv_query_norm = RMSNorm(dim)
        self.kv_attention = CacheAttention(dim, query_heads, kv_heads, head_dim, mrope_section)
        self.kv_ffn_norm, self.kv_ffn = RMSNorm(dim), SwiGLU(dim, ffn_dim)
        self.latent_query_norm, self.latent_memory_norm = RMSNorm(dim), RMSNorm(dim)
        self.latent_attention = _Attention(dim, heads)
        self.final_ffn_norm, self.final_ffn = RMSNorm(dim), SwiGLU(dim, ffn_dim)
        self.output_norm = RMSNorm(dim)
        self.output_projection = nn.Linear(dim, hidden_size, bias=False)
        self.alpha_kv = nn.Parameter(torch.tensor(0.1))
        self.beta_kv = nn.Parameter(torch.tensor(0.1))
        self.alpha_latent = nn.Parameter(torch.tensor(0.1))
        self.beta_final = nn.Parameter(torch.tensor(0.1))

    def forward(self, latents, keys, values, valid, cos, sin, backend='sdpa'):
        if latents.ndim != 3 or latents.shape[1:] != (self.slots, self.hidden_size):
            raise ValueError(f'latents must have shape [N,{self.slots},{self.hidden_size}]')
        projected = self.visual_projection(latents)
        query = self.query_mlp(projected.flatten(1)).reshape(-1, self.interaction_tokens, self.dim)
        query = query + self.alpha_kv * self.kv_attention(self.kv_query_norm(query), keys, values, valid, cos, sin, backend)
        query = query + self.beta_kv * self.kv_ffn(self.kv_ffn_norm(query))
        latent_read = self.latent_attention(
            self.latent_query_norm(query), self.latent_memory_norm(projected),
            torch.ones(projected.shape[:2], dtype=torch.bool, device=latents.device))
        fused = query + self.alpha_latent * latent_read
        fused = fused + self.beta_final * self.final_ffn(self.final_ffn_norm(fused))
        return self.output_projection(self.output_norm(fused))
