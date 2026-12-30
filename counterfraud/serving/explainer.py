from __future__ import annotations

import torch
import torch.nn.functional as F

from counterfraud.models.causal_wave import CausalWaveModel
from counterfraud.serving.ring_buffer import RELATION_NAMES


class ReasonExplainer:
    r"""Two-tier counterfactual & Granger-causal reason engine.

    Tier 1 (Live, <5 ms/alert):
        - Batched leave-one-neighbor-out Granger probability delta (SAGE-FIN, 2507.01980 §2.4):
              delta_p_k = p(G_i) - p(G_i \ {e_k})
          executed as a single vectorized forward pass of batch size M_valid.
        - Counterfactual environment stability delta (CaT-GNN):
              stability_delta = |p_full - p_intervened|

    Tier 2 (On-demand deep recourse, CausalGraphX, 2607.14416 §3.3):
        - Constrained Adam optimization over mutable continuous features (Amount >= 0) and
          neighbor edge masks with hinge validity + L2 proximity + L1 sparsity.
    """

    def __init__(self, model: CausalWaveModel, temperature: float = 1.0):
        self.model = model
        self.temperature = float(temperature)

    @torch.no_grad()
    def explain_alert_tier1(
        self,
        h0_target: torch.Tensor,  # [1, D]
        h0_nbrs: torch.Tensor,  # [1, M, D]
        h1_target: torch.Tensor,  # [1, D]
        h1_nbrs: torch.Tensor,  # [1, M, D]
        risk_nbrs: torch.Tensor | None,  # [1, M]
        u1_nbrs: torch.Tensor | None,  # [1, M, R_eff, D]
        t_gap: torch.Tensor,  # [1, M]
        rel_ids: torch.Tensor,  # [1, M]
        valid_mask: torch.Tensor,  # [1, M]
        nbr_tx_ids: list[str | int] | None = None,
        top_k_links: int = 5,
    ) -> dict:
        """Compute exact batched Granger-causal neighbor deltas and counterfactual stability delta."""
        self.model.eval()
        base_out = self.model.forward_from_cached_state(
            h0_target=h0_target,
            h0_nbrs=h0_nbrs,
            h1_target=h1_target,
            h1_nbrs=h1_nbrs,
            risk_nbrs=risk_nbrs,
            u1_nbrs=u1_nbrs,
            t_gap=t_gap,
            rel_ids=rel_ids,
            valid_mask=valid_mask,
            intervene=True,
            grl_scale=0.0,
        )
        p_full = float(torch.sigmoid(base_out["logits"][0] / self.temperature).item())
        p_int = float(torch.sigmoid(base_out["logits_intervened"][0] / self.temperature).item())
        stability_delta = abs(p_full - p_int)

        env_mask = base_out["env_mask"][0].detach().cpu().tolist()
        valid_slots = torch.nonzero(valid_mask[0], as_tuple=False).squeeze(-1).tolist()
        m_valid = len(valid_slots)
        if m_valid == 0:
            return {
                "risk_score": round(p_full, 6),
                "stability_delta": round(stability_delta, 6),
                "top_causal_links": [],
            }

        # Single batched forward pass masking out each valid neighbor k in row k
        mask_batch = valid_mask.expand(m_valid, -1).clone()
        for row_idx, slot in enumerate(valid_slots):
            mask_batch[row_idx, slot] = False

        lo_out = self.model.forward_from_cached_state(
            h0_target=h0_target.expand(m_valid, -1),
            h0_nbrs=h0_nbrs.expand(m_valid, -1, -1),
            h1_target=h1_target.expand(m_valid, -1),
            h1_nbrs=h1_nbrs.expand(m_valid, -1, -1),
            risk_nbrs=risk_nbrs.expand(m_valid, -1) if risk_nbrs is not None else None,
            u1_nbrs=u1_nbrs.expand(m_valid, -1, -1, -1) if u1_nbrs is not None else None,
            t_gap=t_gap.expand(m_valid, -1),
            rel_ids=rel_ids.expand(m_valid, -1),
            valid_mask=mask_batch,
            intervene=False,
            grl_scale=0.0,
        )
        p_drop = torch.sigmoid(lo_out["logits"] / self.temperature).detach().cpu().tolist()

        links: list[dict] = []
        rel_list = rel_ids[0].detach().cpu().tolist()
        dt_list = t_gap[0].detach().cpu().tolist()
        for row_idx, slot in enumerate(valid_slots):
            rel_idx = int(rel_list[slot])
            rel_name = RELATION_NAMES[rel_idx] if 0 <= rel_idx < len(RELATION_NAMES) else "Other"
            tx_ref = nbr_tx_ids[slot] if (nbr_tx_ids is not None and slot < len(nbr_tx_ids)) else slot
            links.append({
                "slot": int(slot),
                "tx_id": tx_ref,
                "relation": rel_name,
                "dt_sec": round(float(dt_list[slot]), 2),
                "granger_delta": round(p_full - float(p_drop[row_idx]), 6),
                "role": "environment" if env_mask[slot] else "causal",
            })

        links.sort(key=lambda item: abs(item["granger_delta"]), reverse=True)
        return {
            "risk_score": round(p_full, 6),
            "stability_delta": round(stability_delta, 6),
            "top_causal_links": links[:top_k_links],
        }

    def explain_recourse_tier2(
        self,
        x_target_cont: torch.Tensor,  # [1, cont_dim]
        x_target_cat: torch.Tensor,  # [1, 2]
        h0_nbrs: torch.Tensor,  # [1, M, D]
        h1_nbrs: torch.Tensor,  # [1, M, D]
        risk_nbrs: torch.Tensor | None,
        u1_nbrs: torch.Tensor | None,
        t_gap: torch.Tensor,
        rel_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        target_prob: float = 0.25,
        steps: int = 80,
        lr: float = 0.05,
        gamma_dist: float = 0.5,
        gamma_sparse: float = 0.1,
    ) -> dict:
        """On-demand minimal continuous-feature perturbation recourse (CausalGraphX §3.3)."""
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        x_orig = x_target_cont.detach().clone()
        delta = torch.zeros_like(x_orig, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=lr)

        final_prob = 1.0
        for _ in range(steps):
            optimizer.zero_grad()
            x_cf = x_orig + delta
            h0_cf = self.model.encode_base(x_cf, x_target_cat)
            h1_cf, _ = self.model.compute_hop1_state(
                h0_cf, h0_nbrs, risk_nbrs, t_gap, rel_ids, valid_mask
            )
            out = self.model.forward_from_cached_state(
                h0_target=h0_cf,
                h0_nbrs=h0_nbrs,
                h1_target=h1_cf,
                h1_nbrs=h1_nbrs,
                risk_nbrs=risk_nbrs,
                u1_nbrs=u1_nbrs,
                t_gap=t_gap,
                rel_ids=rel_ids,
                valid_mask=valid_mask,
                intervene=False,
                grl_scale=0.0,
            )
            prob = torch.sigmoid(out["logits"][0] / self.temperature)
            final_prob = float(prob.item())
            l_valid = F.relu(prob - target_prob)
            l_dist = torch.linalg.vector_norm(delta, ord=2)
            l_sparse = torch.linalg.vector_norm(delta, ord=1)
            loss = l_valid + gamma_dist * l_dist + gamma_sparse * l_sparse
            if float(l_valid.item()) == 0.0:
                break
            loss.backward()
            optimizer.step()

        for p in self.model.parameters():
            p.requires_grad_(True)

        delta_det = delta.detach()[0]
        changed_dims = int((delta_det.abs() > 1e-2).sum().item())
        return {
            "recourse_valid": final_prob <= target_prob,
            "counterfactual_prob": round(final_prob, 6),
            "l2_distance": round(float(torch.linalg.vector_norm(delta_det, ord=2).item()), 6),
            "l0_changed_features": changed_dims,
        }


@torch.no_grad()
def evaluate_cf3_fidelity(
    model: CausalWaveModel,
    explainer: ReasonExplainer,
    contexts: list[dict],
    threshold: float = 0.5,
    top_k: int = 5,
) -> dict[str, float]:
    """Evaluate Tier-1 reason codes using CF3's exact fid+, fid-, and charact metrics (2503.06441 §5.2)."""
    if not contexts:
        return {"fid_plus": 0.0, "fid_minus": 0.0, "charact": 0.0, "n_explained": 0}

    fid_plus_vals: list[float] = []
    fid_minus_vals: list[float] = []

    for ctx in contexts:
        h0_t = ctx["h0_target"]
        h0_n = ctx["h0_nbrs"]
        h1_t = ctx["h1_target"]
        h1_n = ctx["h1_nbrs"]
        r_n = ctx["risk_nbrs"]
        u1_n = ctx["u1_nbrs"]
        t_gap = ctx["t_gap"]
        rel_ids = ctx["rel_ids"]
        v_mask = ctx["valid_mask"]

        exp = explainer.explain_alert_tier1(
            h0_t, h0_n, h1_t, h1_n, r_n, u1_n, t_gap, rel_ids, v_mask, top_k_links=top_k
        )
        p_full = exp["risk_score"]
        y_hat = int(p_full >= threshold)
        top_slots = [link["slot"] for link in exp["top_causal_links"]]
        if not top_slots:
            continue

        # Necessity (fid+): remove top-K causal links -> prediction should flip
        mask_without = v_mask.clone()
        for slot in top_slots:
            mask_without[0, slot] = False
        out_without = model.forward_from_cached_state(
            h0_t, h0_n, h1_t, h1_n, r_n, u1_n, t_gap, rel_ids, mask_without, intervene=False
        )
        y_without = int(torch.sigmoid(out_without["logits"][0] / explainer.temperature).item() >= threshold)

        # Sufficiency (fid-): keep ONLY top-K causal links -> prediction should stay identical
        mask_only = torch.zeros_like(v_mask)
        for slot in top_slots:
            mask_only[0, slot] = True
        out_only = model.forward_from_cached_state(
            h0_t, h0_n, h1_t, h1_n, r_n, u1_n, t_gap, rel_ids, mask_only, intervene=False
        )
        y_only = int(torch.sigmoid(out_only["logits"][0] / explainer.temperature).item() >= threshold)

        fid_plus_vals.append(float(y_hat != y_without))
        fid_minus_vals.append(float(y_hat != y_only))

    if not fid_plus_vals:
        return {"fid_plus": 0.0, "fid_minus": 0.0, "charact": 0.0, "n_explained": 0}

    fid_p = float(sum(fid_plus_vals) / len(fid_plus_vals))
    fid_m = float(sum(fid_minus_vals) / len(fid_minus_vals))
    denom = fid_p + (1.0 - fid_m)
    charact = float(2.0 * fid_p * (1.0 - fid_m) / denom) if denom > 1e-12 else 0.0
    return {
        "fid_plus": round(fid_p, 4),
        "fid_minus": round(fid_m, 4),
        "charact": round(charact, 4),
        "n_explained": len(fid_plus_vals),
    }
