from __future__ import annotations

import torch
from torch import nn

from counterfraud.causal.adversary import ConfounderAdversary
from counterfraud.causal.spectral_inspector import (
    LearnableCausalIntervener,
    SpectralGuidedInspector,
)
from counterfraud.data.causal_graph import CausalGraphStore
from counterfraud.layers.beta_wavelet import CausalBetaWaveletBranch
from counterfraud.layers.causal_temporal import CausalTemporalLayer

MODEL_PRESETS: dict[str, dict] = {
    "nano": {
        "hidden_dim": 64,
        "num_layers": 1,
        "heads": 4,
        "time_dim": 16,
        "use_beta_wavelet": True,
        "hetero_wavelet": False,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_causal_pl": True,
        "use_grl_adversary": True,
    },
    "base_homo": {
        "hidden_dim": 128,
        "num_layers": 2,
        "heads": 4,
        "time_dim": 16,
        "use_beta_wavelet": True,
        "hetero_wavelet": False,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_causal_pl": True,
        "use_grl_adversary": True,
    },
    "base": {
        "hidden_dim": 128,
        "num_layers": 2,
        "heads": 4,
        "time_dim": 16,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_causal_pl": True,
        "use_grl_adversary": True,
    },
}


class CausalWaveModel(nn.Module):
    """Clean-room 7-paper amalgam for leakage-free temporal fraud detection.

    Combines:
    - GTAN (2412.18287): Masked UniMP risk embeddings + 2-layer attribute-driven gated residual
    - CaT-GNN (2402.14708): Pre-dropout CausalInspector + CaT-PL learnable convex mixup
    - BWGNN (2205.15508): Causal order-2 Beta wavelet bank on past-only directed Laplacian
    - CausalGraphX (2607.14416): Train-only GRL confounder adversary on Location & Type

    Designed so offline 2-hop batch execution (`forward_batch`) and online O(M) streaming
    execution (`forward_from_cached_state`) produce mathematically identical representations.
    """

    def __init__(
        self,
        cont_dim: int,
        cat_dims: list[int],
        emb_dim: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        time_dim: int = 16,
        num_relations: int = 4,
        env_ratio: float = 0.25,
        eta_spec: float = 0.25,
        top_k: int = 5,
        intervener_mode: str = "pl",
        dropout: float = 0.1,
        use_gtan_risk: bool = True,
        use_gtan_gate: bool = True,
        use_beta_wavelet: bool = True,
        hetero_wavelet: bool = True,
        use_causal_pl: bool = True,
        use_grl_adversary: bool = True,
    ):
        super().__init__()
        if num_layers not in (1, 2):
            raise ValueError(f"num_layers must be 1 or 2, got {num_layers}")

        self.cont_dim = cont_dim
        self.cat_dims = list(cat_dims)
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.time_dim = time_dim
        self.num_relations = num_relations
        self.use_gtan_risk = use_gtan_risk
        self.use_gtan_gate = use_gtan_gate
        self.use_beta_wavelet = use_beta_wavelet
        self.hetero_wavelet = hetero_wavelet
        self.use_causal_pl = use_causal_pl
        self.use_grl_adversary = use_grl_adversary

        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_classes, emb_dim) for num_classes in cat_dims
        ])
        in_dim = cont_dim + len(cat_dims) * emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # GTAN masked risk embedding: 0=benign, 1=fraud, 2=unlabeled/masked (frozen zero vector)
        self.risk_embedding = nn.Embedding(3, hidden_dim, padding_idx=2)
        if not use_gtan_risk:
            nn.init.zeros_(self.risk_embedding.weight)
            self.risk_embedding.weight.requires_grad = False

        self.temporal_layers = nn.ModuleList([
            CausalTemporalLayer(
                hidden_dim=hidden_dim,
                heads=heads,
                time_dim=time_dim,
                num_relations=num_relations,
                dropout=dropout,
                use_gtan_gate=use_gtan_gate,
            )
            for _ in range(num_layers)
        ])

        self.inspector = SpectralGuidedInspector(env_ratio=env_ratio, eta_spec=eta_spec)
        self.intervener = LearnableCausalIntervener(
            hidden_dim=hidden_dim,
            heads=heads,
            top_k=top_k,
            mode=intervener_mode if use_causal_pl else "beta",
        )

        if use_beta_wavelet:
            self.wavelet_branch = CausalBetaWaveletBranch(
                hidden_dim=hidden_dim,
                num_relations=num_relations,
                hetero=hetero_wavelet,
                dropout=dropout,
            )
            fused_dim = hidden_dim * 2
        else:
            self.wavelet_branch = None
            fused_dim = hidden_dim

        self.fused_dim = fused_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        if use_grl_adversary and len(cat_dims) > 0:
            self.adversary = ConfounderAdversary(in_dim=fused_dim, cat_dims=cat_dims, dropout=dropout)
        else:
            self.adversary = None

    def encode_base(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """Encode node attributes into base hidden representation h0_base [..., D]."""
        if len(self.cat_embeddings) > 0 and x_cat.numel() > 0:
            embs = [emb(x_cat[..., i]) for i, emb in enumerate(self.cat_embeddings)]
            raw = torch.cat([x_cont] + embs, dim=-1)
        else:
            raw = x_cont
        return self.input_proj(raw)

    def add_risk(self, h: torch.Tensor, risk_state: torch.Tensor | None) -> torch.Tensor:
        if not self.use_gtan_risk or risk_state is None:
            return h
        return h + self.risk_embedding(risk_state)

    def compute_hop1_state(
        self,
        h0_self: torch.Tensor,  # [N, D]
        h0_nbrs: torch.Tensor,  # [N, M, D]
        risk_nbrs: torch.Tensor | None,  # [N, M]
        t_gap: torch.Tensor,  # [N, M]
        rel_ids: torch.Tensor,  # [N, M]
        valid_mask: torch.Tensor,  # [N, M]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute cacheable layer-1 temporal state h1_base and 1-hop wavelet U1 for streaming."""
        if self.num_layers == 2:
            nbr_in = self.add_risk(h0_nbrs, risk_nbrs)
            h1_base, _, _, _ = self.temporal_layers[0](
                h0_self, nbr_in, t_gap, valid_mask, rel_ids=rel_ids
            )
        else:
            h1_base = h0_self

        if self.wavelet_branch is not None:
            x_self = self.wavelet_branch.project_input(h0_self)
            x_nbrs = self.wavelet_branch.project_input(h0_nbrs)
            u1_self = self.wavelet_branch.compute_u1_per_relation(x_self, x_nbrs, rel_ids, valid_mask)
        else:
            u1_self = None

        return h1_base, u1_self

    def forward_from_cached_state(
        self,
        h0_target: torch.Tensor,  # [B, D]
        h0_nbrs: torch.Tensor,  # [B, M1, D]
        h1_target: torch.Tensor,  # [B, D]  (== h0_target if num_layers == 1)
        h1_nbrs: torch.Tensor,  # [B, M1, D] (already includes hop-2 if num_layers == 2)
        risk_nbrs: torch.Tensor | None,  # [B, M1]
        u1_nbrs: torch.Tensor | None,  # [B, M1, R_eff, D] (cached 1-hop wavelet U1)
        t_gap: torch.Tensor,  # [B, M1]
        rel_ids: torch.Tensor,  # [B, M1]
        valid_mask: torch.Tensor,  # [B, M1]
        intervene: bool = True,
        grl_scale: float = 0.0,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """Final-layer forward pass shared by offline 2-hop batching, O(M) streaming, and Tier-1 explainer."""
        final_layer = self.temporal_layers[-1]
        nbr_in = self.add_risk(h1_nbrs, risk_nbrs)

        alpha_raw, values = final_layer.compute_attention(
            h1_target, nbr_in, t_gap, valid_mask, rel_ids=rel_ids
        )
        h_temp, gate = final_layer.aggregate_and_gate(h1_target, alpha_raw, values, valid_mask)

        if self.wavelet_branch is not None:
            if u1_nbrs is None:
                # Graceful fallback if caller omits hop-2 cache (uses 1-hop self as U1)
                x_nbrs = self.wavelet_branch.project_input(h0_nbrs)
                r_eff = self.num_relations if self.hetero_wavelet else 1
                u1_nbrs = x_nbrs.unsqueeze(2).expand(-1, -1, r_eff, -1)
            h_spec, u1_target = self.wavelet_branch.forward_from_cached_u1(
                h0_target, h0_nbrs, u1_nbrs, rel_ids, valid_mask
            )
            z = torch.cat([h_temp, h_spec], dim=-1)
        else:
            h_spec = None
            u1_target = None
            z = h_temp

        logits = self.classifier(z).squeeze(-1)
        out: dict[str, torch.Tensor | list[torch.Tensor] | None] = {
            "logits": logits,
            "z": z,
            "h_temp": h_temp,
            "h_spec": h_spec,
            "u1_target": u1_target,
            "alpha_raw": alpha_raw,
        }

        if intervene:
            env_mask, causal_mask, importance = self.inspector(
                alpha_raw, valid_mask, h_target=h1_target, h_neighbor=nbr_in
            )
            v_int, mix_self_weight = self.intervener(values, importance, env_mask, causal_mask)
            h_temp_int, _ = final_layer.aggregate_and_gate(
                h1_target, alpha_raw, v_int, valid_mask, gate_override=gate
            )
            z_int = torch.cat([h_temp_int, h_spec], dim=-1) if h_spec is not None else h_temp_int
            logits_int = self.classifier(z_int).squeeze(-1)
            out.update({
                "logits_intervened": logits_int,
                "z_intervened": z_int,
                "env_mask": env_mask,
                "causal_mask": causal_mask,
                "importance": importance,
                "mix_self_weight": mix_self_weight,
            })

        if self.adversary is not None and grl_scale > 0.0:
            out["adv_logits"] = self.adversary(z, grl_scale=grl_scale)
        else:
            out["adv_logits"] = None

        return out

    def forward_batch(
        self,
        graph: CausalGraphStore,
        target_ids: torch.Tensor,  # [B]
        cutoff_time: float,
        intervene: bool = True,
        grl_scale: float = 0.0,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """Vectorized deduplicated 2-hop forward pass directly from GPU/RAM-resident CausalGraphStore."""
        sub = graph.gather_two_hop(target_ids)
        h1_ids = sub["h1_ids"]  # [B, M1]
        h1_rels = sub["h1_rels"]
        h1_dt = sub["h1_dt"]
        h1_mask = sub["h1_mask"]

        h2_ids = sub["h2_ids"]  # [B, M1, M2]
        h2_rels = sub["h2_rels"]
        h2_dt = sub["h2_dt"]
        h2_mask = sub["h2_mask"]

        b_size, m1, m2 = h2_ids.shape

        # Deduplicate node attribute encoding across unique node IDs in batch
        all_ids = torch.cat([target_ids, h1_ids.reshape(-1), h2_ids.reshape(-1)])
        unique_ids, inv_idx = torch.unique(all_ids, return_inverse=True)
        unique_h0 = self.encode_base(graph.x_cont[unique_ids], graph.x_cat[unique_ids])

        offset_1 = b_size
        offset_2 = offset_1 + b_size * m1
        h0_target = unique_h0[inv_idx[:offset_1]]  # [B, D]
        h0_hop1 = unique_h0[inv_idx[offset_1:offset_2]].view(b_size, m1, self.hidden_dim)
        h0_hop2 = unique_h0[inv_idx[offset_2:]].view(b_size, m1, m2, self.hidden_dim)

        # Strictly leakage-safe GTAN risk states (center targets ALWAYS masked to 2)
        risk_hop1 = graph.risk_states(h1_ids, cutoff_time=cutoff_time, mask_all=False)
        risk_hop2 = graph.risk_states(h2_ids, cutoff_time=cutoff_time, mask_all=False)

        if self.num_layers == 2:
            # Layer 0 updates both target (from hop1) and hop1 nodes (from hop2)
            layer0 = self.temporal_layers[0]
            h1_target, _, _, _ = layer0(
                h0_target,
                self.add_risk(h0_hop1, risk_hop1),
                h1_dt,
                h1_mask,
                rel_ids=h1_rels,
            )

            h0_hop1_flat = h0_hop1.reshape(b_size * m1, self.hidden_dim)
            h0_hop2_flat = self.add_risk(h0_hop2, risk_hop2).reshape(
                b_size * m1, m2, self.hidden_dim
            )
            h1_hop1_flat, _, _, _ = layer0(
                h0_hop1_flat,
                h0_hop2_flat,
                h2_dt.reshape(b_size * m1, m2),
                h2_mask.reshape(b_size * m1, m2),
                rel_ids=h2_rels.reshape(b_size * m1, m2),
            )
            h1_hop1 = h1_hop1_flat.view(b_size, m1, self.hidden_dim)
        else:
            h1_target = h0_target
            h1_hop1 = h0_hop1

        if self.wavelet_branch is not None:
            x_h1 = self.wavelet_branch.project_input(h0_hop1)
            x_h2 = self.wavelet_branch.project_input(h0_hop2)
            u1_nbrs = self.wavelet_branch.compute_u1_per_relation(x_h1, x_h2, h2_rels, h2_mask)
        else:
            u1_nbrs = None

        return self.forward_from_cached_state(
            h0_target=h0_target,
            h0_nbrs=h0_hop1,
            h1_target=h1_target,
            h1_nbrs=h1_hop1,
            risk_nbrs=risk_hop1,
            u1_nbrs=u1_nbrs,
            t_gap=h1_dt,
            rel_ids=h1_rels,
            valid_mask=h1_mask,
            intervene=intervene,
            grl_scale=grl_scale,
        )


def build_causal_wave_model(
    preset: str,
    cont_dim: int,
    cat_dims: list[int],
    **overrides,
) -> CausalWaveModel:
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}', expected one of {list(MODEL_PRESETS)}")
    cfg = dict(MODEL_PRESETS[preset])
    cfg.update(overrides)
    return CausalWaveModel(cont_dim=cont_dim, cat_dims=cat_dims, **cfg)
