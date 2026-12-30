from __future__ import annotations

import torch
from torch import nn


class SpectralGuidedInspector(nn.Module):
    """Pre-dropout heterophily-aware causal vs. environment neighborhood partitioner.

    Improves over bare CaT-GNN CausalInspector by:
    1. Operating strictly on clean pre-dropout `alpha_raw`.
    2. Optionally boosting neighbor importance with normalized local feature contrast
       `c_ij = ||h_i - h_j||_2 / (mean_k ||h_i - h_k||_2 + eps)` so camouflaged
       high-frequency fraud links are not erroneously relegated to environment slots.
    """

    def __init__(self, env_ratio: float = 0.25, eta_spec: float = 0.25):
        super().__init__()
        if not (0.0 < env_ratio < 1.0):
            raise ValueError(f"env_ratio must be in (0, 1), got {env_ratio}")
        self.env_ratio = env_ratio
        self.eta_spec = eta_spec

    def forward(
        self,
        alpha_raw: torch.Tensor,  # [N, M, H]
        valid_mask: torch.Tensor,  # [N, M] bool
        h_target: torch.Tensor | None = None,  # [N, D]
        h_neighbor: torch.Tensor | None = None,  # [N, M, D]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_batch, m_nbrs, _ = alpha_raw.shape
        attn_mean = alpha_raw.mean(dim=2)  # [N, M]

        if self.eta_spec > 0.0 and h_target is not None and h_neighbor is not None:
            diff_norm = torch.linalg.vector_norm(
                h_target.unsqueeze(1) - h_neighbor, dim=-1
            )  # [N, M]
            valid_f = valid_mask.float()
            mean_diff = (diff_norm * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(
                dim=1, keepdim=True
            ).clamp(min=1.0)
            rel_contrast = diff_norm / (mean_diff + 1e-6)
            importance = attn_mean * (1.0 + self.eta_spec * rel_contrast)
        else:
            importance = attn_mean

        importance = importance * valid_mask.float()
        valid_counts = valid_mask.sum(dim=1)  # [N]

        # Push invalid slots to +inf so valid lowest-importance slots rank first
        masked_scores = importance.masked_fill(~valid_mask, float("inf"))
        order = torch.argsort(masked_scores, dim=1)
        rank = torch.argsort(order, dim=1)

        raw_env = torch.ceil(self.env_ratio * valid_counts.float()).long()
        max_allowed_env = torch.clamp(valid_counts - 1, min=0)
        env_count = torch.min(raw_env, max_allowed_env)

        env_mask = (rank < env_count.unsqueeze(1)) & valid_mask
        causal_mask = valid_mask & (~env_mask)
        return env_mask, causal_mask, importance


class LearnableCausalIntervener(nn.Module):
    """CaT-GNN (PL) Learnable Proportional Causal Mixup Intervener (arXiv:2402.14708 Eq. 4).

    For each environment slot j in E_i, selects the top-k highest-importance causal donors
    {V_c1, ..., V_ck} from C_i (with donor validity masking) and computes a learnable
    convex combination:
        V'_j = a_0 * V_j + sum_{m=1..k} a_m * V_{cm},   sum a = 1
    in a parallel-universe local copy without mutating global neighbor representations.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        heads: int = 4,
        top_k: int = 5,
        mode: str = "pl",
        beta_alpha: float = 2.0,
        beta_beta: float = 2.0,
    ):
        super().__init__()
        if mode not in ("pl", "beta"):
            raise ValueError(f"mode must be 'pl' or 'beta', got '{mode}'")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        self.top_k = top_k
        self.mode = mode
        self.beta_alpha = beta_alpha
        self.beta_beta = beta_beta

        if mode == "pl":
            # Takes flattened [V_j || V_c1 || ... || V_ck] -> (top_k + 1) convex logits
            self.mix_proj = nn.Linear((top_k + 1) * hidden_dim, top_k + 1)
        else:
            self.mix_proj = None

    def forward(
        self,
        values: torch.Tensor,  # [N, M, H, d_h]
        importance: torch.Tensor,  # [N, M]
        env_mask: torch.Tensor,  # [N, M] bool
        causal_mask: torch.Tensor,  # [N, M] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_batch, m_nbrs, heads, head_dim = values.shape
        k_eff = min(self.top_k, m_nbrs)

        causal_scores = importance.masked_fill(~causal_mask, float("-inf"))
        topk_scores, topk_idx = torch.topk(causal_scores, k=k_eff, dim=1)  # [N, k_eff]
        valid_topk = topk_scores > float("-inf")  # [N, k_eff]
        no_causal_row = ~causal_mask.any(dim=1)  # [N]

        if self.mode == "beta" or self.mix_proj is None:
            col_probs = valid_topk.float()
            col_probs = torch.where(
                no_causal_row.unsqueeze(1),
                torch.full_like(col_probs, 1.0 / k_eff),
                col_probs,
            )
            col_probs = col_probs / col_probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
            samples = torch.multinomial(col_probs, num_samples=m_nbrs, replacement=True)
            selected_idx = torch.gather(topk_idx, 1, samples)
            x_c = torch.gather(
                values, 1, selected_idx.view(n_batch, m_nbrs, 1, 1).expand(-1, -1, heads, head_dim)
            )
            beta_dist = torch.distributions.Beta(self.beta_alpha, self.beta_beta)
            lam = beta_dist.sample((n_batch, m_nbrs)).to(device=values.device, dtype=values.dtype)
            mixed = lam.view(n_batch, m_nbrs, 1, 1) * values + (
                1.0 - lam.view(n_batch, m_nbrs, 1, 1)
            ) * x_c
            v_int = torch.where(env_mask.view(n_batch, m_nbrs, 1, 1), mixed, values)
            v_int = torch.where(no_causal_row.view(n_batch, 1, 1, 1), values, v_int)
            return v_int, lam

        # PL mode: learnable convex weights over [V_j, V_c1, ..., V_ck]
        v_flat = values.reshape(n_batch, m_nbrs, self.hidden_dim)  # [N, M, D]
        donors = torch.gather(
            v_flat, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        )  # [N, k_eff, D]

        # Pad donors to self.top_k if M < self.top_k
        if k_eff < self.top_k:
            pad_k = self.top_k - k_eff
            donors = torch.cat(
                [donors, torch.zeros((n_batch, pad_k, self.hidden_dim), device=values.device, dtype=values.dtype)],
                dim=1,
            )
            valid_topk = torch.cat(
                [valid_topk, torch.zeros((n_batch, pad_k), device=values.device, dtype=torch.bool)],
                dim=1,
            )

        donors_exp = donors.unsqueeze(1).expand(-1, m_nbrs, -1, -1)  # [N, M, top_k, D]
        candidates = torch.cat([v_flat.unsqueeze(2), donors_exp], dim=2)  # [N, M, top_k + 1, D]
        cand_concat = candidates.reshape(n_batch, m_nbrs, (self.top_k + 1) * self.hidden_dim)

        logits_a = self.mix_proj(cand_concat)  # [N, M, top_k + 1]
        self_valid = torch.ones((n_batch, m_nbrs, 1), device=values.device, dtype=torch.bool)
        donor_valid = valid_topk.unsqueeze(1).expand(-1, m_nbrs, -1)  # [N, M, top_k]
        cand_valid = torch.cat([self_valid, donor_valid], dim=2)

        logits_a = logits_a.masked_fill(~cand_valid, float("-inf"))
        weights_a = torch.softmax(logits_a, dim=-1)  # [N, M, top_k + 1]

        mixed_flat = (weights_a.unsqueeze(-1) * candidates).sum(dim=2)  # [N, M, D]
        mixed = mixed_flat.reshape(n_batch, m_nbrs, heads, head_dim)

        v_int = torch.where(env_mask.view(n_batch, m_nbrs, 1, 1), mixed, values)
        v_int = torch.where(no_causal_row.view(n_batch, 1, 1, 1), values, v_int)
        return v_int, weights_a[:, :, 0]
