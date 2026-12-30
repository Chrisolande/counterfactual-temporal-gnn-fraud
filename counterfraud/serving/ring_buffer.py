from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import torch

from counterfraud.conformal.protocp import ProtoCPWrapper
from counterfraud.models.causal_wave import CausalWaveModel

RELATION_NAMES = ("Source", "Target", "Location", "Type")


@dataclass
class RingEntry:
    tx_id: str | int
    timestamp: float
    h0_base: torch.Tensor  # [D]
    h1_base: torch.Tensor  # [D]
    u1_bw: torch.Tensor | None  # [R_eff, D]
    z: torch.Tensor  # [fused_dim]
    probs: torch.Tensor  # [2]
    rel_deg: torch.Tensor  # [4]
    motif: torch.Tensor  # [2]
    a_tilde: torch.Tensor | None  # [2]
    risk_state: int = 2  # 0=benign, 1=fraud, 2=unlabeled


class CausalEntityRingBuffer:
    """O(M) constant-memory online streaming engine for 2-hop CausalWaveModel + ProtoCP.

    Maintains bounded deques (maxlen=10) per entity across (Source, Target, Location, Type),
    caching each past transaction's (h0_base, h1_base, u1_bw, risk_state, a_tilde).
    When a new transaction arrives at time t_i, a single 1-hop lookup over strictly past
    entries (t_j < t_i) computes exact 2-layer temporal attention and exact C=2 causal
    Beta-wavelet filtering in O(M) time with zero future leakage.
    """

    def __init__(
        self,
        model: CausalWaveModel,
        protocp: ProtoCPWrapper | None = None,
        temperature: float = 1.0,
        decision_threshold: float = 0.5,
        max_per_relation: int = 10,
        max_neighbors: int = 16,
        relation_quotas: tuple[int, int, int, int] = (6, 6, 2, 2),
        device: torch.device | str = "cpu",
    ):
        self.model = model
        self.protocp = protocp
        self.temperature = float(temperature)
        self.decision_threshold = float(decision_threshold)
        self.max_per_relation = max_per_relation
        self.max_neighbors = max_neighbors
        self.relation_quotas = relation_quotas
        self.device = torch.device(device)

        self.rings: list[dict[object, deque[RingEntry]]] = [
            defaultdict(lambda: deque(maxlen=max_per_relation)) for _ in range(4)
        ]
        self.entries_by_id: dict[str | int, RingEntry] = {}

    def update_label(self, tx_id: str | int, label: int) -> bool:
        """Record a confirmed historical chargeback/benign label (0 or 1) in O(1)."""
        if label not in (0, 1, 2):
            raise ValueError(f"label must be 0, 1, or 2, got {label}")
        entry = self.entries_by_id.get(tx_id)
        if entry is None:
            return False
        entry.risk_state = int(label)
        return True

    def retrieve_past_neighbors(
        self,
        entities: tuple[object, object, object, object],
        timestamp: float,
    ) -> tuple[list[tuple[RingEntry, int]], torch.Tensor]:
        """Collect strictly past (t_j < timestamp) neighbors deduplicated in recency order."""
        candidates: list[tuple[RingEntry, int]] = []
        for rel_id, entity_val in enumerate(entities):
            ring = self.rings[rel_id].get(entity_val)
            if not ring:
                continue
            for entry in ring:
                if entry.timestamp < timestamp:
                    candidates.append((entry, rel_id))

        candidates.sort(key=lambda item: item[0].timestamp, reverse=True)
        seen: set[str | int] = set()
        deduped: list[tuple[RingEntry, int]] = []
        rel_deg = torch.zeros(4, dtype=torch.float32, device=self.device)
        for entry, rel_id in candidates:
            if entry.tx_id not in seen:
                seen.add(entry.tx_id)
                deduped.append((entry, rel_id))
                rel_deg[rel_id] += 1.0

        # Balanced per-relation selection matching CausalGraphStore.select_balanced_neighbors
        if len(deduped) > self.max_neighbors:
            counts = [0, 0, 0, 0]
            selected: list[tuple[RingEntry, int]] = []
            leftovers: list[tuple[RingEntry, int]] = []
            for item in deduped:
                _, rel_id = item
                if 0 <= rel_id < len(self.relation_quotas) and counts[rel_id] < self.relation_quotas[rel_id]:
                    counts[rel_id] += 1
                    selected.append(item)
                else:
                    leftovers.append(item)
            if len(selected) < self.max_neighbors:
                selected.extend(leftovers[: self.max_neighbors - len(selected)])
            selected = selected[: self.max_neighbors]
            selected.sort(key=lambda item: item[0].timestamp, reverse=True)
            return selected, rel_deg

        return deduped, rel_deg

    @torch.no_grad()
    def ingest_and_score(
        self,
        tx_id: str | int,
        timestamp: float,
        entities: tuple[object, object, object, object],
        x_cont: torch.Tensor,  # [cont_dim]
        x_cat: torch.Tensor,  # [2]
        intervene: bool = False,
        return_context: bool = False,
    ) -> dict:
        """Score one incoming transaction in O(M) and append its state to the 4 entity rings."""
        self.model.eval()
        x_cont_t = x_cont.to(self.device, dtype=torch.float32).unsqueeze(0)
        x_cat_t = x_cat.to(self.device, dtype=torch.long).unsqueeze(0)

        h0_target = self.model.encode_base(x_cont_t, x_cat_t)  # [1, D]
        nbr_pairs, rel_deg = self.retrieve_past_neighbors(entities, timestamp)
        m_cap = self.max_neighbors
        m_act = len(nbr_pairs)
        d = self.model.hidden_dim

        h0_nbrs = torch.zeros((1, m_cap, d), dtype=torch.float32, device=self.device)
        h1_nbrs = torch.zeros((1, m_cap, d), dtype=torch.float32, device=self.device)
        risk_nbrs = torch.full((1, m_cap), 2, dtype=torch.long, device=self.device)
        t_gap = torch.zeros((1, m_cap), dtype=torch.float32, device=self.device)
        rel_ids = torch.full((1, m_cap), 4, dtype=torch.long, device=self.device)
        valid_mask = torch.zeros((1, m_cap), dtype=torch.bool, device=self.device)

        if self.model.wavelet_branch is not None:
            r_eff = self.model.num_relations if self.model.hetero_wavelet else 1
            u1_nbrs: torch.Tensor | None = torch.zeros(
                (1, m_cap, r_eff, d), dtype=torch.float32, device=self.device
            )
        else:
            u1_nbrs = None

        if m_act > 0:
            for slot, (entry, rel_id) in enumerate(nbr_pairs):
                h0_nbrs[0, slot] = entry.h0_base
                h1_nbrs[0, slot] = entry.h1_base
                risk_nbrs[0, slot] = entry.risk_state
                t_gap[0, slot] = max(0.0, float(timestamp - entry.timestamp))
                rel_ids[0, slot] = rel_id
                valid_mask[0, slot] = True
                if u1_nbrs is not None and entry.u1_bw is not None:
                    u1_nbrs[0, slot] = entry.u1_bw

        h1_target, u1_target = self.model.compute_hop1_state(
            h0_target, h0_nbrs, risk_nbrs, t_gap, rel_ids, valid_mask
        )

        out = self.model.forward_from_cached_state(
            h0_target=h0_target,
            h0_nbrs=h0_nbrs,
            h1_target=h1_target,
            h1_nbrs=h1_nbrs,
            risk_nbrs=risk_nbrs,
            u1_nbrs=u1_nbrs,
            t_gap=t_gap,
            rel_ids=rel_ids,
            valid_mask=valid_mask,
            intervene=intervene,
            grl_scale=0.0,
        )

        raw_logit = float(out["logits"][0].item())
        cal_prob = float(torch.sigmoid(out["logits"][0] / self.temperature).item())
        probs_vec = torch.tensor([1.0 - cal_prob, cal_prob], dtype=torch.float32, device=self.device)
        z_vec = out["z"][0]

        # Strictly causal local motif stats matching CausalGraphStore
        hop2_deg_sum = sum(float(entry.rel_deg.sum().item()) for entry, _ in nbr_pairs)
        total_deg = float(rel_deg.sum().item())
        max_rel_deg = float(rel_deg.max().item())
        motif_vec = torch.tensor(
            [
                float(torch.log1p(torch.tensor(hop2_deg_sum)).item()),
                float(torch.log1p(torch.tensor(max_rel_deg * (1.0 if total_deg > 1.0 else 0.0))).item()),
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Optional post-hoc Mondrian ProtoCP triage
        a_tilde_vec: torch.Tensor | None = None
        conformal_set: list[int] | None = None
        if self.protocp is not None:
            self.protocp.eval()
            z_nbrs_p = torch.zeros((1, m_cap, self.model.fused_dim), dtype=torch.float32, device=self.device)
            p_nbrs_p = torch.zeros((1, m_cap, 2), dtype=torch.float32, device=self.device)
            d_nbrs_p = torch.zeros((1, m_cap, 4), dtype=torch.float32, device=self.device)
            m_nbrs_p = torch.zeros((1, m_cap, 2), dtype=torch.float32, device=self.device)
            a_nbrs_p = torch.zeros((1, m_cap, 2), dtype=torch.float32, device=self.device)
            for slot, (entry, _) in enumerate(nbr_pairs):
                z_nbrs_p[0, slot] = entry.z
                p_nbrs_p[0, slot] = entry.probs
                d_nbrs_p[0, slot] = entry.rel_deg
                m_nbrs_p[0, slot] = entry.motif
                a_nbrs_p[0, slot] = entry.a_tilde if entry.a_tilde is not None else (1.0 - entry.probs)

            p_res = self.protocp.compute_intermediate_scores(
                z_self=z_vec.unsqueeze(0),
                z_nbrs=z_nbrs_p,
                probs_self=probs_vec.unsqueeze(0),
                probs_nbrs=p_nbrs_p,
                deg_self=rel_deg.unsqueeze(0),
                deg_nbrs=d_nbrs_p,
                motif_self=motif_vec.unsqueeze(0),
                motif_nbrs=m_nbrs_p,
                valid_mask=valid_mask,
            )
            a_tilde_vec = p_res["a_tilde"][0]
            a_tg = self.protocp.diffuse_scores(
                p_res["a_tilde"], a_nbrs_p, p_res["alpha"], valid_mask
            )
            sets, decisions = self.protocp.predict_sets(a_tg)
            conformal_set = sets[0]
            decision = decisions[0]
        else:
            decision = "BLOCK" if cal_prob >= self.decision_threshold else "ALLOW"

        # Commit transaction to ring buffers for future transactions
        new_entry = RingEntry(
            tx_id=tx_id,
            timestamp=float(timestamp),
            h0_base=h0_target[0].detach(),
            h1_base=h1_target[0].detach(),
            u1_bw=u1_target[0].detach() if u1_target is not None else None,
            z=z_vec.detach(),
            probs=probs_vec.detach(),
            rel_deg=rel_deg.detach(),
            motif=motif_vec.detach(),
            a_tilde=a_tilde_vec.detach() if a_tilde_vec is not None else None,
            risk_state=2,
        )
        for rel_id, entity_val in enumerate(entities):
            self.rings[rel_id][entity_val].append(new_entry)
        self.entries_by_id[tx_id] = new_entry

        result: dict = {
            "tx_id": tx_id,
            "logit": raw_logit,
            "risk_score": round(cal_prob, 6),
            "decision": decision,
        }
        if conformal_set is not None:
            result["conformal_set"] = conformal_set
        if intervene and "logits_intervened" in out and out["logits_intervened"] is not None:
            p_int = float(torch.sigmoid(out["logits_intervened"][0] / self.temperature).item())
            result["stability_delta"] = round(abs(cal_prob - p_int), 6)

        if return_context:
            result["context"] = {
                "h0_target": h0_target,
                "h0_nbrs": h0_nbrs,
                "h1_target": h1_target,
                "h1_nbrs": h1_nbrs,
                "risk_nbrs": risk_nbrs,
                "u1_nbrs": u1_nbrs,
                "t_gap": t_gap,
                "rel_ids": rel_ids,
                "valid_mask": valid_mask,
                "nbr_pairs": nbr_pairs,
                "out": out,
            }
        return result
