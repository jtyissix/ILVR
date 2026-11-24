"""Full-history interaction without a separate question-image branch."""
import torch
from torch import nn
from src.interaction.fusion import RMSNorm, SwiGLU
from src.sft1.modules import (_Attention, _check_dimensions, _positive_integer,
                              _valid_mask, WarmupImageAdapter)

__all__ = ['InteractionCore', 'WarmupImageAdapter']


class InteractionCore(nn.Module):
    """Helper query -> causal prefix memory -> helper latent read."""
    def __init__(self, hidden_size, dim=1024, heads=8, ffn_dim=4096,
                 slots=16, interaction_tokens=3):
        super().__init__()
        _check_dimensions(hidden_size, dim, heads, ffn_dim)
        _positive_integer("slots", slots)
        _positive_integer("interaction_tokens", interaction_tokens)
        self.hidden_size = hidden_size
        self.dim = dim
        self.slots = slots
        self.interaction_tokens = interaction_tokens
        self.visual_projection = nn.Linear(hidden_size, dim, bias=False)
        nn.init.xavier_uniform_(self.visual_projection.weight)
        self.query_mlp = nn.Sequential(
            nn.Linear(slots * dim, dim, bias=True), nn.SiLU(),
            nn.Linear(dim, interaction_tokens * dim, bias=True),
        )
        for layer in self.query_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.text_projection = nn.Linear(hidden_size, dim, bias=False)
        self.text_query_norm, self.text_memory_norm = RMSNorm(dim), RMSNorm(dim)
        self.text_attention = _Attention(dim, heads)
        self.text_ffn_norm = RMSNorm(dim)
        self.text_ffn = SwiGLU(dim, ffn_dim)
        self.latent_query_norm, self.latent_memory_norm = RMSNorm(dim), RMSNorm(dim)
        self.latent_attention = _Attention(dim, heads)
        self.final_ffn_norm = RMSNorm(dim)
        self.final_ffn = SwiGLU(dim, ffn_dim)
        self.output_norm = RMSNorm(dim)
        self.output_projection = nn.Linear(dim, hidden_size, bias=False)
        self.alpha_text = nn.Parameter(torch.tensor(0.1))
        self.beta_text = nn.Parameter(torch.tensor(0.1))
        self.alpha_latent = nn.Parameter(torch.tensor(0.1))
        self.beta_final = nn.Parameter(torch.tensor(0.1))

    def build_query(self, latents):
        if latents.ndim != 3 or latents.shape[1:] != (self.slots, self.hidden_size):
            raise ValueError(f"latents must have shape [N,{self.slots},{self.hidden_size}]")
        projected = self.visual_projection(latents)
        # Slot order is adapter query order in SFT1, spatial pooling order in SFT2.
        query = self.query_mlp(projected.reshape(projected.shape[0], self.slots * self.dim))
        return query.reshape(latents.shape[0], self.interaction_tokens, self.dim), projected

    def forward(self, text, latents, text_mask):
        """Return [N,K,H]; each query reads its own sample's valid causal history."""
        query, projected_latents = self.build_query(latents)
        if text.ndim != 3 or text.shape[0] != latents.shape[0] or text.shape[-1] != self.hidden_size:
            raise ValueError(f"text must have shape [N,T,{self.hidden_size}]")
        if text.device != latents.device:
            raise ValueError("text and latents must share a device")
        valid = _valid_mask(text_mask, text.shape[:2], text.device, "text_mask")
        text_memory = self.text_projection(text.masked_fill(~valid.unsqueeze(-1), 0))
        query = query + self.alpha_text * self.text_attention(
            self.text_query_norm(query), self.text_memory_norm(text_memory), valid,
        )
        query = query + self.beta_text * self.text_ffn(self.text_ffn_norm(query))
        latent_read = self.latent_attention(
            self.latent_query_norm(query), self.latent_memory_norm(projected_latents),
            torch.ones(projected_latents.shape[:2], dtype=torch.bool, device=latents.device),
        )
        fused = query + self.alpha_latent * latent_read
        fused = fused + self.beta_final * self.final_ffn(self.final_ffn_norm(fused))
        return self.output_projection(self.output_norm(fused))


