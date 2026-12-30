from __future__ import annotations

import torch
from torch import nn


class CausalBetaWaveletBranch(nn.Module):
    """Order C=2 Causal Beta-Wavelet Spectral Branch (adapted from BWGNN, arXiv:2205.15508).

    Computes exact scaled Beta wavelet band-pass filters on the strictly past-only directed
    random-walk Laplacian L_r = I - P_r (t_j < t_i), guaranteeing zero future leakage while
    preserving signed spatial responses for heterophilic camouflage detection:
        W_{0,2}(X) = (3/8) * (X + 2*U1 + U2)     [Low-pass]
        W_{1,1}(X) = (3/4) * (X - U2)            [Band-pass: 2-hop contrast]
        W_{2,0}(X) = (3/8) * (X - 2*U1 + U2)     [High-pass: 1-hop & 2-hop anomaly]
    where U1 = P_r X and U2 = P_r U1 (with fallback P_r X[i] = X[i] when deg_r^-(i) == 0).

    Supports both `hetero=True` (per-relation propagation + element-wise max pooling across
    the 4 relations) and `hetero=False` (homogeneous all-relation propagation).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_relations: int = 4,
        hetero: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        self.hetero = hetero

        self.in_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        if hetero:
            self.rel_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in range(num_relations)
            ])
        else:
            self.rel_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            ])
        self.out_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def causal_mean_pool(
        x_self: torch.Tensor,  # [..., D]
        x_nbrs: torch.Tensor,  # [..., M, D]
        mask: torch.Tensor,  # [..., M] bool
    ) -> torch.Tensor:
        """Compute P X = mean over valid past neighbors; fallback to x_self when degree is 0."""
        weights = mask.float().unsqueeze(-1)  # [..., M, 1]
        deg = weights.sum(dim=-2)  # [..., 1]
        nbr_sum = (x_nbrs * weights).sum(dim=-2)  # [..., D]
        has_nbr = deg > 0.0
        nbr_mean = nbr_sum / deg.clamp(min=1.0)
        return torch.where(has_nbr, nbr_mean, x_self)

    @staticmethod
    def beta_wavelet_bands(
        x_self: torch.Tensor,
        u1: torch.Tensor,
        u2: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate exact order-2 scaled Beta wavelet bands [W_{0,2} || W_{1,1} || W_{2,0}]."""
        w_low = 0.375 * (x_self + 2.0 * u1 + u2)
        w_band = 0.75 * (x_self - u2)
        w_high = 0.375 * (x_self - 2.0 * u1 + u2)
        return torch.cat([w_low, w_band, w_high], dim=-1)

    def project_input(self, h: torch.Tensor) -> torch.Tensor:
        return self.in_proj(h)

    def compute_u1_per_relation(
        self,
        x_self: torch.Tensor,  # [..., D]
        x_nbrs: torch.Tensor,  # [..., M, D]
        rel_ids: torch.Tensor,  # [..., M]
        valid_mask: torch.Tensor,  # [..., M]
    ) -> torch.Tensor:
        """Compute 1-hop past mean U1 for each relation (or 1 merged slot if hetero=False).

        Returns tensor of shape [..., R_eff, D] where R_eff = num_relations if hetero else 1.
        """
        if not self.hetero:
            u1 = self.causal_mean_pool(x_self, x_nbrs, valid_mask)
            return u1.unsqueeze(-2)

        u1_list = []
        for r in range(self.num_relations):
            r_mask = valid_mask & (rel_ids == r)
            u1_list.append(self.causal_mean_pool(x_self, x_nbrs, r_mask))
        return torch.stack(u1_list, dim=-2)

    def forward_from_cached_u1(
        self,
        h_target: torch.Tensor,  # [B, D]
        h_nbrs: torch.Tensor,  # [B, M1, D]
        u1_nbrs: torch.Tensor,  # [B, M1, R_eff, D] (already projected + 1-hop pooled!)
        rel_ids: torch.Tensor,  # [B, M1]
        valid_mask: torch.Tensor,  # [B, M1]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact C=2 causal Beta wavelet given cached 1-hop U1 of neighbors (O(M1) streaming!).

        Returns:
            h_spec: [B, D] spectral output embedding.
            u1_target: [B, R_eff, D] 1-hop U1 for the target (cacheable for future transactions).
        """
        x_t = self.in_proj(h_target)  # [B, D]
        x_n = self.in_proj(h_nbrs)  # [B, M1, D]

        if not self.hetero:
            u1_t = self.causal_mean_pool(x_t, x_n, valid_mask)  # [B, D]
            u2_t = self.causal_mean_pool(u1_t, u1_nbrs[:, :, 0, :], valid_mask)  # [B, D]
            bands = self.beta_wavelet_bands(x_t, u1_t, u2_t)
            h_spec = self.out_norm(self.rel_mlps[0](bands))
            return h_spec, u1_t.unsqueeze(1)

        rel_outputs = []
        u1_target_list = []
        for r in range(self.num_relations):
            r_mask = valid_mask & (rel_ids == r)
            u1_r = self.causal_mean_pool(x_t, x_n, r_mask)  # [B, D]
            u2_r = self.causal_mean_pool(u1_r, u1_nbrs[:, :, r, :], r_mask)  # [B, D]
            bands_r = self.beta_wavelet_bands(x_t, u1_r, u2_r)
            rel_outputs.append(self.rel_mlps[r](bands_r))
            u1_target_list.append(u1_r)

        stacked = torch.stack(rel_outputs, dim=1)  # [B, R, D]
        pooled = stacked.max(dim=1).values  # [B, D] (BWGNN Hetero max-pooling)
        return self.out_norm(pooled), torch.stack(u1_target_list, dim=1)

    def forward_two_hop(
        self,
        h_target: torch.Tensor,  # [B, D]
        h_hop1: torch.Tensor,  # [B, M1, D]
        h_hop2: torch.Tensor,  # [B, M1, M2, D]
        rel_hop1: torch.Tensor,  # [B, M1]
        mask_hop1: torch.Tensor,  # [B, M1]
        rel_hop2: torch.Tensor,  # [B, M1, M2]
        mask_hop2: torch.Tensor,  # [B, M1, M2]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full offline 2-hop forward pass (mathematically identical to forward_from_cached_u1)."""
        x_h1 = self.in_proj(h_hop1)  # [B, M1, D]
        x_h2 = self.in_proj(h_hop2)  # [B, M1, M2, D]
        u1_nbrs = self.compute_u1_per_relation(x_h1, x_h2, rel_hop2, mask_hop2)  # [B, M1, R_eff, D]
        return self.forward_from_cached_u1(h_target, h_hop1, u1_nbrs, rel_hop1, mask_hop1)
