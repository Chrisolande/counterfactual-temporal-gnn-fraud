from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def map_set_to_decision(pred_set: list[int]) -> str:
    """Deterministic operational 3-way triage mapping from conformal prediction set."""
    if pred_set == [0]:
        return "ALLOW"
    if pred_set == [1]:
        return "BLOCK"
    return "REVIEW"


def kmeans_pp_init(embeddings: torch.Tensor, num_clusters: int, seed: int = 42) -> torch.Tensor:
    """Deterministic k-means++ seeding in cosine-normalized embedding space."""
    if embeddings.shape[0] == 0:
        return torch.randn(num_clusters, embeddings.shape[-1], device=embeddings.device)
    normed = F.normalize(embeddings.detach().float(), dim=-1)
    n_samples = normed.shape[0]
    if n_samples <= num_clusters:
        repeats = math.ceil(num_clusters / n_samples)
        return normed.repeat(repeats, 1)[:num_clusters].clone()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    first = int(torch.randint(0, n_samples, (1,), generator=gen).item())
    centers = [normed[first]]
    min_dist = torch.full((n_samples,), float("inf"), device=normed.device)

    for _ in range(1, num_clusters):
        c_last = centers[-1].unsqueeze(0)
        cos_dist = (1.0 - (normed @ c_last.T).squeeze(-1)).clamp(min=0.0)
        min_dist = torch.minimum(min_dist, cos_dist)
        probs = min_dist / min_dist.sum().clamp(min=1e-12)
        next_idx = int(torch.multinomial(probs.cpu(), 1, generator=gen).item())
        centers.append(normed[next_idx])

    return torch.stack(centers, dim=0)


class ProtoCPWrapper(nn.Module):
    """Post-hoc Temporal Graph Prototype-Conditioned Conformal Prediction (arXiv:2608.15768).

    Operates on frozen backbone embeddings `z` [N, D] and calibrated probabilities `p` [N, 2]:
    1. Learns fraud (M=15) & normal (N=10) prototypes with history-only attention pooling.
    2. Computes prototype-conditioned relative nonconformity scores over neighbor probs,
       per-relation causal in-degrees, and log-scaled 2-hop/recurrence motif stats.
    3. Applies one-step strictly past-only temporal score diffusion (beta=0.5).
    4. Calibrates class-conditional (Mondrian) quantiles (q_0, q_1) on a held-out half of
       Cal-Val so fraud coverage remains >= 1 - alpha even under severe prior shift.
    """

    def __init__(
        self,
        emb_dim: int,
        num_fraud_protos: int = 15,
        num_norm_protos: int = 10,
        deg_dim: int = 4,
        motif_dim: int = 2,
        diffusion_beta: float = 0.5,
        margin_gamma: float = 1.0,
        surrogate_temp: float = 0.1,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_fraud_protos = num_fraud_protos
        self.num_norm_protos = num_norm_protos
        self.deg_dim = deg_dim
        self.motif_dim = motif_dim
        self.diffusion_beta = diffusion_beta
        self.margin_gamma = margin_gamma
        self.surrogate_temp = surrogate_temp

        self.fraud_protos = nn.Parameter(torch.randn(num_fraud_protos, emb_dim) * 0.1)
        self.norm_protos = nn.Parameter(torch.randn(num_norm_protos, emb_dim) * 0.1)

        self.attn_mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Relative-difference vector r_i:
        # [mu(p)(2), delta(p)(2), p - mu(p)(2), mu(d)(deg_dim), delta(d)(deg_dim),
        #  mu(m)(motif_dim), delta(m)(motif_dim), d_f(1), d_n(1)]
        rel_dim = 6 + 2 * deg_dim + 2 * motif_dim + 2
        self.rel_dim = rel_dim
        self.rel_mlp = nn.Sequential(
            nn.Linear(rel_dim, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )
        self.lambda_rel = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        self.register_buffer("q_benign", torch.tensor(0.95, dtype=torch.float32))
        self.register_buffer("q_fraud", torch.tensor(0.95, dtype=torch.float32))
        self.register_buffer("alpha_cal", torch.tensor(0.05, dtype=torch.float32))

    def init_prototypes_from_embeddings(
        self,
        z_train: torch.Tensor,
        y_train: torch.Tensor,
        seed: int = 42,
    ) -> None:
        with torch.no_grad():
            fraud_z = z_train[y_train == 1]
            norm_z = z_train[y_train == 0]
            if fraud_z.shape[0] > 0:
                self.fraud_protos.copy_(kmeans_pp_init(fraud_z, self.num_fraud_protos, seed=seed))
            if norm_z.shape[0] > 0:
                self.norm_protos.copy_(kmeans_pp_init(norm_z, self.num_norm_protos, seed=seed + 1))

    def compute_attention_and_subgraph(
        self,
        z_self: torch.Tensor,  # [N, D]
        z_nbrs: torch.Tensor,  # [N, M, D]
        valid_mask: torch.Tensor,  # [N, M]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute history-only attention weights alpha [N, M], subgraph s_i [N, D], and proto distances."""
        n_batch, m_nbrs, _ = z_nbrs.shape
        z_exp = z_self.unsqueeze(1).expand(-1, m_nbrs, -1)
        pair_feat = torch.cat([z_exp, z_nbrs], dim=-1)  # [N, M, 2*D]
        logits = self.attn_mlp(pair_feat).squeeze(-1)  # [N, M]
        logits = logits.masked_fill(~valid_mask, float("-inf"))
        alpha = torch.softmax(logits, dim=1)
        alpha = torch.nan_to_num(alpha, nan=0.0)

        has_nbr = valid_mask.any(dim=1, keepdim=True)
        s_nbr = (alpha.unsqueeze(-1) * z_nbrs).sum(dim=1)
        s_i = torch.where(has_nbr, s_nbr, z_self)

        s_norm = F.normalize(s_i, dim=-1)
        pf_norm = F.normalize(self.fraud_protos, dim=-1)
        pn_norm = F.normalize(self.norm_protos, dim=-1)

        d_f = (1.0 - s_norm @ pf_norm.T).min(dim=1).values  # [N]
        d_n = (1.0 - s_norm @ pn_norm.T).min(dim=1).values  # [N]
        return alpha, s_i, d_f, d_n

    @staticmethod
    def weighted_mean_and_dev(
        g_self: torch.Tensor,  # [N, C]
        g_nbrs: torch.Tensor,  # [N, M, C]
        alpha: torch.Tensor,  # [N, M]
        valid_mask: torch.Tensor,  # [N, M]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_nbr = valid_mask.any(dim=1, keepdim=True)
        w = alpha.unsqueeze(-1)
        mu = (w * g_nbrs).sum(dim=1)
        mu = torch.where(has_nbr, mu, g_self)
        delta = (w * torch.abs(g_self.unsqueeze(1) - g_nbrs)).sum(dim=1)
        delta = torch.where(has_nbr, delta, torch.zeros_like(g_self))
        return mu, delta

    def compute_intermediate_scores(
        self,
        z_self: torch.Tensor,  # [N, D]
        z_nbrs: torch.Tensor,  # [N, M, D]
        probs_self: torch.Tensor,  # [N, 2]
        probs_nbrs: torch.Tensor,  # [N, M, 2]
        deg_self: torch.Tensor,  # [N, deg_dim]
        deg_nbrs: torch.Tensor,  # [N, M, deg_dim]
        motif_self: torch.Tensor,  # [N, motif_dim]
        motif_nbrs: torch.Tensor,  # [N, M, motif_dim]
        valid_mask: torch.Tensor,  # [N, M]
    ) -> dict[str, torch.Tensor]:
        """Compute intermediate relative-aware nonconformity score a_tilde [N, 2] & distances."""
        alpha, s_i, d_f, d_n = self.compute_attention_and_subgraph(z_self, z_nbrs, valid_mask)

        mu_p, delta_p = self.weighted_mean_and_dev(probs_self, probs_nbrs, alpha, valid_mask)
        mu_d, delta_d = self.weighted_mean_and_dev(deg_self, deg_nbrs, alpha, valid_mask)
        mu_m, delta_m = self.weighted_mean_and_dev(motif_self, motif_nbrs, alpha, valid_mask)

        r_vec = torch.cat(
            [
                mu_p,
                delta_p,
                probs_self - mu_p,
                mu_d,
                delta_d,
                mu_m,
                delta_m,
                d_f.unsqueeze(-1),
                d_n.unsqueeze(-1),
            ],
            dim=-1,
        )
        base_ncs = 1.0 - probs_self  # [N, 2]
        rel_shift = self.rel_mlp(r_vec)  # [N, 2]
        a_tilde = base_ncs + self.lambda_rel * rel_shift

        return {
            "a_tilde": a_tilde,
            "alpha": alpha,
            "s_i": s_i,
            "d_f": d_f,
            "d_n": d_n,
        }

    def diffuse_scores(
        self,
        a_tilde_self: torch.Tensor,  # [N, 2]
        a_tilde_nbrs: torch.Tensor,  # [N, M, 2]
        alpha: torch.Tensor,  # [N, M]
        valid_mask: torch.Tensor,  # [N, M]
    ) -> torch.Tensor:
        """One-step strictly past-only temporal score diffusion (arXiv:2608.15768 §4.3)."""
        has_nbr = valid_mask.any(dim=1, keepdim=True)
        nbr_diffused = (alpha.unsqueeze(-1) * a_tilde_nbrs).sum(dim=1)
        mixed = self.diffusion_beta * a_tilde_self + (1.0 - self.diffusion_beta) * nbr_diffused
        return torch.where(has_nbr, mixed, a_tilde_self)

    def prototype_loss(self, d_f: torch.Tensor, d_n: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float()
        loss_fraud = d_f + F.relu(self.margin_gamma - d_n)
        loss_norm = d_n + F.relu(self.margin_gamma - d_f)
        return (y * loss_fraud + (1.0 - y) * loss_norm).mean()

    @staticmethod
    def mondrian_quantiles(
        scores: torch.Tensor,  # [N, 2]
        targets: torch.Tensor,  # [N] in {0, 1}
        alpha: float = 0.05,
    ) -> tuple[float, float]:
        """Exact finite-sample class-conditional (Mondrian) split conformal quantiles."""
        qs: list[float] = []
        for cls_id in (0, 1):
            cls_scores = scores[targets == cls_id, cls_id].detach().cpu().numpy()
            n_y = len(cls_scores)
            if n_y == 0:
                qs.append(1.0)
                continue
            sorted_s = np.sort(cls_scores)
            k_y = int(math.ceil((n_y + 1) * (1.0 - alpha)))
            k_y = min(max(k_y, 1), n_y)
            qs.append(float(sorted_s[k_y - 1]))
        return qs[0], qs[1]

    def fit_and_calibrate(
        self,
        z_all: torch.Tensor,  # [N_total, D]
        probs_all: torch.Tensor,  # [N_total, 2]
        deg_all: torch.Tensor,  # [N_total, 4]
        motif_all: torch.Tensor,  # [N_total, 2]
        nbr_ids: torch.Tensor,  # [N_total, M]
        nbr_mask: torch.Tensor,  # [N_total, M]
        train_idx: torch.Tensor,
        cal_idx: torch.Tensor,
        y_all: torch.Tensor,
        alpha: float = 0.05,
        proto_epochs: int = 30,
        joint_epochs: int = 50,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> dict[str, float]:
        """Staged ProtoCP training on first 50% of Cal-Val + strict Mondrian quantiles on second 50%."""
        device = z_all.device
        self.to(device)

        # Initialize prototype bank on train embeddings
        self.init_prototypes_from_embeddings(z_all[train_idx], y_all[train_idx], seed=seed)

        # Chronological 50/50 split of Cal-Val: fit parameters on first half, quantiles on second half
        n_cal = len(cal_idx)
        mid = max(1, n_cal // 2)
        fit_idx = cal_idx[:mid]
        q_idx = cal_idx[mid:]

        # Precompute neighbor index sets for fit_idx (1-hop for diffusion)
        fit_nbrs = nbr_ids[fit_idx]
        fit_mask = nbr_mask[fit_idx]
        fit_y = y_all[fit_idx]

        # Unique nodes needed to evaluate a_tilde for both fit_idx and their 1-hop neighbors
        active_nodes, inv = torch.unique(
            torch.cat([fit_idx, fit_nbrs.reshape(-1)]), return_inverse=True
        )
        inv_self = inv[: len(fit_idx)]
        inv_nbrs = inv[len(fit_idx) :].view_as(fit_nbrs)

        active_nbrs = nbr_ids[active_nodes]
        active_mask = nbr_mask[active_nodes]

        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-4)
        total_epochs = proto_epochs + joint_epochs

        self.train()
        for epoch in range(total_epochs):
            optimizer.zero_grad()
            res_active = self.compute_intermediate_scores(
                z_self=z_all[active_nodes],
                z_nbrs=z_all[active_nbrs],
                probs_self=probs_all[active_nodes],
                probs_nbrs=probs_all[active_nbrs],
                deg_self=deg_all[active_nodes],
                deg_nbrs=deg_all[active_nbrs],
                motif_self=motif_all[active_nodes],
                motif_nbrs=motif_all[active_nbrs],
                valid_mask=active_mask,
            )
            a_tilde_self = res_active["a_tilde"][inv_self]
            a_tilde_nbrs = res_active["a_tilde"][inv_nbrs]
            alpha_self = res_active["alpha"][inv_self]
            d_f_self = res_active["d_f"][inv_self]
            d_n_self = res_active["d_n"][inv_self]

            l_proto = self.prototype_loss(d_f_self, d_n_self, fit_y)

            if epoch < proto_epochs:
                loss = l_proto
            else:
                a_tg = self.diffuse_scores(a_tilde_self, a_tilde_nbrs, alpha_self, fit_mask)
                with torch.no_grad():
                    q0_cur, q1_cur = self.mondrian_quantiles(a_tg, fit_y, alpha=alpha)
                q_vec = torch.tensor([q0_cur, q1_cur], device=device, dtype=a_tg.dtype)
                q_target = q_vec[fit_y]

                # Surrogate efficiency & coverage losses (protocp.md §3.1)
                eff_soft = torch.sigmoid((q_vec.unsqueeze(0) - a_tg) / self.surrogate_temp)
                l_eff = eff_soft.sum(dim=1).mean()
                true_scores = a_tg.gather(1, fit_y.unsqueeze(1)).squeeze(1)
                l_cov = F.relu((true_scores - q_target) / self.surrogate_temp).mean()

                progress = (epoch - proto_epochs) / max(1, joint_epochs - 1)
                lambda_proto = 0.1 * (1.0 - 0.9 * progress)
                loss = 1.0 * l_cov + 0.5 * l_eff + lambda_proto * l_proto

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            optimizer.step()

        # Final frozen quantile calibration strictly on held-out second half q_idx
        self.eval()
        with torch.no_grad():
            scores_q = self.score_indices(
                z_all, probs_all, deg_all, motif_all, nbr_ids, nbr_mask, q_idx
            )
            q0, q1 = self.mondrian_quantiles(scores_q, y_all[q_idx], alpha=alpha)
            self.q_benign.fill_(q0)
            self.q_fraud.fill_(q1)
            self.alpha_cal.fill_(alpha)

        return {
            "q_benign": q0,
            "q_fraud": q1,
            "alpha": alpha,
            "n_fit": int(len(fit_idx)),
            "n_quantile_holdout": int(len(q_idx)),
        }

    @torch.no_grad()
    def score_indices(
        self,
        z_all: torch.Tensor,
        probs_all: torch.Tensor,
        deg_all: torch.Tensor,
        motif_all: torch.Tensor,
        nbr_ids: torch.Tensor,
        nbr_mask: torch.Tensor,
        eval_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute diffused nonconformity scores a_tg [len(eval_idx), 2] for arbitrary target indices."""
        eval_nbrs = nbr_ids[eval_idx]
        eval_mask = nbr_mask[eval_idx]
        active_nodes, inv = torch.unique(
            torch.cat([eval_idx, eval_nbrs.reshape(-1)]), return_inverse=True
        )
        inv_self = inv[: len(eval_idx)]
        inv_nbrs = inv[len(eval_idx) :].view_as(eval_nbrs)
        active_nbrs = nbr_ids[active_nodes]
        active_mask = nbr_mask[active_nodes]

        res = self.compute_intermediate_scores(
            z_self=z_all[active_nodes],
            z_nbrs=z_all[active_nbrs],
            probs_self=probs_all[active_nodes],
            probs_nbrs=probs_all[active_nbrs],
            deg_self=deg_all[active_nodes],
            deg_nbrs=deg_all[active_nbrs],
            motif_self=motif_all[active_nodes],
            motif_nbrs=motif_all[active_nbrs],
            valid_mask=active_mask,
        )
        return self.diffuse_scores(
            res["a_tilde"][inv_self],
            res["a_tilde"][inv_nbrs],
            res["alpha"][inv_self],
            eval_mask,
        )

    @torch.no_grad()
    def predict_sets(
        self,
        scores: torch.Tensor,  # [N, 2]
        q_benign: float | None = None,
        q_fraud: float | None = None,
    ) -> tuple[list[list[int]], list[str]]:
        qb = float(self.q_benign.item()) if q_benign is None else q_benign
        qf = float(self.q_fraud.item()) if q_fraud is None else q_fraud
        s_np = scores.detach().cpu().numpy()

        sets: list[list[int]] = []
        decisions: list[str] = []
        for row in s_np:
            pset: list[int] = []
            if row[0] <= qb:
                pset.append(0)
            if row[1] <= qf:
                pset.append(1)
            sets.append(pset)
            decisions.append(map_set_to_decision(pset))
        return sets, decisions


def evaluate_conformal(
    scores: torch.Tensor,
    targets: torch.Tensor,
    q_benign: float,
    q_fraud: float,
) -> dict[str, float]:
    """Compute marginal & class-wise coverage, efficiency (empty set -> 2), and triage rates."""
    s_np = scores.detach().cpu().numpy()
    y_np = targets.detach().cpu().numpy().astype(int)

    in_0 = s_np[:, 0] <= q_benign
    in_1 = s_np[:, 1] <= q_fraud

    covered = np.where(y_np == 1, in_1, in_0).astype(float)
    raw_size = in_0.astype(int) + in_1.astype(int)
    # Per ProtoCP Appendix sec:metric: empty prediction sets count as size |Y|=2 for efficiency
    eff_size = np.where(raw_size == 0, 2, raw_size).astype(float)

    fraud_mask = y_np == 1
    benign_mask = y_np == 0

    allow_mask = in_0 & (~in_1)
    block_mask = in_1 & (~in_0)
    review_mask = (~allow_mask) & (~block_mask)

    return {
        "marginal_coverage": float(covered.mean()),
        "marginal_efficiency": float(eff_size.mean()),
        "fraud_coverage": float(covered[fraud_mask].mean()) if fraud_mask.any() else 0.0,
        "fraud_efficiency": float(eff_size[fraud_mask].mean()) if fraud_mask.any() else 0.0,
        "benign_coverage": float(covered[benign_mask].mean()) if benign_mask.any() else 0.0,
        "benign_efficiency": float(eff_size[benign_mask].mean()) if benign_mask.any() else 0.0,
        "empty_set_rate": float((raw_size == 0).mean()),
        "allow_rate": float(allow_mask.mean()),
        "block_rate": float(block_mask.mean()),
        "review_rate": float(review_mask.mean()),
        "n_eval": int(len(y_np)),
    }


def evaluate_temporal_drift(
    scores: torch.Tensor,
    targets: torch.Tensor,
    q_benign: float,
    q_fraud: float,
    num_windows: int = 4,
) -> list[dict[str, float]]:
    """Evaluate conformal stability across chronological test windows (matching ProtoCP Table 5)."""
    n_total = len(targets)
    boundaries = np.linspace(0, n_total, num_windows + 1, dtype=int)
    windows: list[dict[str, float]] = []
    for w_idx in range(num_windows):
        lo, hi = int(boundaries[w_idx]), int(boundaries[w_idx + 1])
        metrics = evaluate_conformal(scores[lo:hi], targets[lo:hi], q_benign, q_fraud)
        metrics["window"] = w_idx + 1
        metrics["fraud_rate"] = float(targets[lo:hi].float().mean().item())
        windows.append(metrics)
    return windows
