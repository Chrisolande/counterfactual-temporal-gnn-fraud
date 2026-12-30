from __future__ import annotations

import math

import torch
from torch import nn

from counterfraud.layers.time import HarmonicTimeEncoder


class CausalTemporalLayer(nn.Module):
    """Multi-head relational temporal attention with pre-dropout alpha & GTAN gated residual.

    Key upgrades over bare CaT-GNN TemporalAttentionLayer:
    1. Returns clean pre-dropout `alpha_raw` so downstream CausalInspector never ranks
       randomly zeroed slots.
    2. Adds GTAN (arXiv:2412.18287 Eq. 4) attribute-driven gated residual
       `z_i = g_i * m_i + (1 - g_i) * h_i` so noisy neighborhoods can fall back to
       self-transaction representations.
    3. Exposes `aggregate_and_gate(...)` cleanly so counterfactual value interventions
       (`V_int`) reuse the exact same attention weights, projection, and residual gate.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        heads: int = 4,
        time_dim: int = 16,
        num_relations: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
        use_gtan_gate: bool = True,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.time_dim = time_dim
        self.num_relations = num_relations
        self.use_gtan_gate = use_gtan_gate

        self.time_encoder = HarmonicTimeEncoder(time_dim)
        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_o = nn.Linear(hidden_dim, hidden_dim)

        self.rel_embed = nn.Embedding(num_relations + 1, heads)
        self.attn_vec = nn.Parameter(torch.empty(heads, 2 * self.head_dim + time_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.scale = 1.0 / math.sqrt(2 * self.head_dim + time_dim)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        if use_gtan_gate:
            self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.gate_proj = None
        self.norm = nn.LayerNorm(hidden_dim)

    def compute_attention(
        self,
        h_target: torch.Tensor,  # [N, D]
        h_neighbor: torch.Tensor,  # [N, M, D]
        t_gap: torch.Tensor,  # [N, M]
        valid_mask: torch.Tensor,  # [N, M] bool
        rel_ids: torch.Tensor | None = None,  # [N, M] long
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute clean pre-dropout attention weights alpha_raw [N, M, H] and values V [N, M, H, d_h]."""
        n_batch, m_nbrs, _ = h_neighbor.shape
        heads, head_dim = self.heads, self.head_dim

        t_emb = self.time_encoder(t_gap)  # [N, M, time_dim]

        q = self.w_q(h_target).view(n_batch, 1, heads, head_dim).expand(-1, m_nbrs, -1, -1)
        k = self.w_k(h_neighbor).view(n_batch, m_nbrs, heads, head_dim)
        v = self.w_v(h_neighbor).view(n_batch, m_nbrs, heads, head_dim)

        t_exp = t_emb.unsqueeze(2).expand(-1, -1, heads, -1)
        concat = torch.cat([q, k, t_exp], dim=-1)  # [N, M, H, 2*d_h + time_dim]

        logits = self.leaky_relu((concat * self.attn_vec).sum(dim=-1) * self.scale)  # [N, M, H]
        if rel_ids is not None:
            logits = logits + self.rel_embed(rel_ids)

        logits = logits.masked_fill(~valid_mask.unsqueeze(-1), float("-inf"))
        alpha_raw = torch.softmax(logits, dim=1)
        alpha_raw = torch.nan_to_num(alpha_raw, nan=0.0)
        return alpha_raw, v

    def aggregate_and_gate(
        self,
        h_target: torch.Tensor,  # [N, D]
        alpha_raw: torch.Tensor,  # [N, M, H]
        values: torch.Tensor,  # [N, M, H, d_h]
        valid_mask: torch.Tensor,  # [N, M] bool
        gate_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Aggregate neighbor values with attention dropout and apply GTAN gated residual."""
        n_batch = h_target.shape[0]
        alpha_agg = self.attn_dropout(alpha_raw)
        agg = (alpha_agg.unsqueeze(-1) * values).sum(dim=1).reshape(n_batch, self.hidden_dim)
        msg = self.out_dropout(self.w_o(agg))

        has_neighbors = valid_mask.any(dim=1, keepdim=True).float()
        msg = msg * has_neighbors

        if self.use_gtan_gate and self.gate_proj is not None:
            gate = (
                gate_override
                if gate_override is not None
                else torch.sigmoid(self.gate_proj(torch.cat([h_target, msg], dim=-1)))
            )
            h_out = self.norm(gate * msg + (1.0 - gate) * h_target)
            return h_out, gate

        h_out = self.norm(h_target + msg)
        return h_out, None

    def forward(
        self,
        h_target: torch.Tensor,
        h_neighbor: torch.Tensor,
        t_gap: torch.Tensor,
        valid_mask: torch.Tensor,
        rel_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        alpha_raw, values = self.compute_attention(
            h_target, h_neighbor, t_gap, valid_mask, rel_ids=rel_ids
        )
        h_out, gate = self.aggregate_and_gate(h_target, alpha_raw, values, valid_mask)
        return h_out, alpha_raw, values, gate
