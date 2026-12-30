from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from counterfraud.conformal.protocp import ProtoCPWrapper
from counterfraud.data.features import transform_raw_features
from counterfraud.models.causal_wave import CausalWaveModel
from counterfraud.serving.explainer import ReasonExplainer
from counterfraud.serving.ring_buffer import CausalEntityRingBuffer

TIME_SPANS = (2, 3, 5, 15, 20, 50, 100, 150, 200, 300, 864, 2590, 5100, 10000, 24000)


class FraudEngine:
    """High-level user-facing streaming fraud scoring and triage engine.

    Supports:
        engine = load_engine("checkpoints/base_sffsd.pt", device="auto")
        results = engine.score(df, explain="alerts")
    """

    def __init__(
        self,
        model: CausalWaveModel,
        scaler_mean: torch.Tensor,
        scaler_scale: torch.Tensor,
        cat_vocabs: dict[str, dict[str, int]],
        protocp: ProtoCPWrapper | None = None,
        temperature: float = 1.0,
        decision_threshold: float = 0.5,
        max_neighbors: int = 16,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.protocp = protocp.to(self.device).eval() if protocp is not None else None
        self.scaler_mean = scaler_mean.detach().cpu().numpy().astype(np.float32)
        self.scaler_scale = np.where(
            scaler_scale.detach().cpu().numpy() == 0.0, 1.0, scaler_scale.detach().cpu().numpy()
        ).astype(np.float32)
        self.cat_vocabs = cat_vocabs
        self.temperature = float(temperature)
        self.decision_threshold = float(decision_threshold)

        self.ring = CausalEntityRingBuffer(
            model=self.model,
            protocp=self.protocp,
            temperature=self.temperature,
            decision_threshold=self.decision_threshold,
            max_neighbors=max_neighbors,
            device=self.device,
        )
        self.explainer = ReasonExplainer(model=self.model, temperature=self.temperature)
        # Per-source causal raw history for online 122-dim feature extraction
        self.source_history: dict[object, list[tuple[float, float, object, object, object]]] = defaultdict(list)

    def update_label(self, tx_id: str | int, label: int) -> bool:
        return self.ring.update_label(tx_id, label)

    def extract_online_features(
        self,
        timestamp: float,
        source: object,
        target: object,
        amount: float,
        location: object,
        tx_type: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute strictly causal 122-dim multi-window features + <UNK>-safe categorical IDs."""
        hist = self.source_history[source]
        hist.append((float(timestamp), float(amount), target, location, tx_type))
        # Trim history older than max span (24000) to keep memory bounded
        cutoff_oldest = timestamp - TIME_SPANS[-1]
        if len(hist) > 64 and hist[0][0] < cutoff_oldest:
            hist[:] = [item for item in hist if item[0] >= cutoff_oldest]

        fe = np.zeros(len(TIME_SPANS) * 8 + 2, dtype=np.float32)
        fe[0] = float(amount)
        fe[1] = float(np.log1p(max(0.0, float(amount))))

        times_arr = np.array([h[0] for h in hist], dtype=np.float64)
        amts_arr = np.array([h[1] for h in hist], dtype=np.float32)
        tgts_list = [h[2] for h in hist]
        locs_list = [h[3] for h in hist]
        types_list = [h[4] for h in hist]

        for s_idx, span in enumerate(TIME_SPANS):
            base_col = 2 + s_idx * 8
            lb = int(np.searchsorted(times_arr, timestamp - span, side="left"))
            win_amts = amts_arr[lb:]
            cnt = len(win_amts)
            tot = float(np.sum(win_amts))
            avg = tot / cnt
            std = float(np.std(win_amts)) if cnt > 1 else 0.0
            fe[base_col + 0] = avg
            fe[base_col + 1] = tot
            fe[base_col + 2] = std
            fe[base_col + 3] = float(amount - avg)
            fe[base_col + 4] = float(cnt)
            fe[base_col + 5] = float(len(set(tgts_list[lb:])))
            fe[base_col + 6] = float(len(set(locs_list[lb:])))
            fe[base_col + 7] = float(len(set(types_list[lb:])))

        fe_comp = transform_raw_features(fe)
        scaled = np.clip((fe_comp - self.scaler_mean) / self.scaler_scale, -10.0, 10.0).astype(np.float32)
        loc_id = self.cat_vocabs.get("Location", {}).get(str(location), 0)
        type_id = self.cat_vocabs.get("Type", {}).get(str(tx_type), 0)
        return (
            torch.tensor(scaled, dtype=torch.float32),
            torch.tensor([loc_id, type_id], dtype=torch.long),
        )

    def score(
        self,
        data: pd.DataFrame | str | Path,
        explain: str = "alerts",
        top_k_links: int = 5,
    ) -> tuple[list[dict], dict[str, float]]:
        """Score a transaction stream chronologically.

        Args:
            data: DataFrame or CSV path with columns Time, Source, Target, Amount, Location, Type.
            explain: 'none', 'alerts' (BLOCK/REVIEW only), or 'all'.
        Returns:
            (records, latency_stats)
        """
        df = pd.read_csv(data) if isinstance(data, (str, Path)) else data.copy()
        df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

        records: list[dict] = []
        score_times_ms: list[float] = []
        explain_times_ms: list[float] = []

        for idx, row in df.iterrows():
            tx_id = row["tx_id"] if "tx_id" in df.columns else f"tx_{idx}"
            t_start = time.perf_counter()
            x_cont, x_cat = self.extract_online_features(
                timestamp=float(row["Time"]),
                source=row["Source"],
                target=row["Target"],
                amount=float(row["Amount"]),
                location=row["Location"],
                tx_type=row["Type"],
            )
            want_ctx = explain in ("alerts", "all")
            res = self.ring.ingest_and_score(
                tx_id=tx_id,
                timestamp=float(row["Time"]),
                entities=(row["Source"], row["Target"], row["Location"], row["Type"]),
                x_cont=x_cont,
                x_cat=x_cat,
                intervene=False,
                return_context=want_ctx,
            )
            score_times_ms.append((time.perf_counter() - t_start) * 1000.0)

            ctx = res.pop("context", None)
            should_explain = explain == "all" or (
                explain == "alerts" and res["decision"] in ("BLOCK", "REVIEW")
            )
            if should_explain and ctx is not None:
                e_start = time.perf_counter()
                nbr_tx_ids = [pair[0].tx_id for pair in ctx["nbr_pairs"]]
                exp = self.explainer.explain_alert_tier1(
                    h0_target=ctx["h0_target"],
                    h0_nbrs=ctx["h0_nbrs"],
                    h1_target=ctx["h1_target"],
                    h1_nbrs=ctx["h1_nbrs"],
                    risk_nbrs=ctx["risk_nbrs"],
                    u1_nbrs=ctx["u1_nbrs"],
                    t_gap=ctx["t_gap"],
                    rel_ids=ctx["rel_ids"],
                    valid_mask=ctx["valid_mask"],
                    nbr_tx_ids=nbr_tx_ids,
                    top_k_links=top_k_links,
                )
                explain_times_ms.append((time.perf_counter() - e_start) * 1000.0)
                res["stability_delta"] = exp["stability_delta"]
                res["top_causal_links"] = exp["top_causal_links"]

            records.append(res)

        stats = {
            "n_scored": len(records),
            "mean_score_ms": round(float(np.mean(score_times_ms)), 3) if score_times_ms else 0.0,
            "p95_score_ms": round(float(np.percentile(score_times_ms, 95)), 3) if score_times_ms else 0.0,
            "mean_explain_ms": round(float(np.mean(explain_times_ms)), 3) if explain_times_ms else 0.0,
            "n_explained": len(explain_times_ms),
        }
        return records, stats

    def save_bundle(self, path: str | Path, metadata: dict | None = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": {
                "cont_dim": self.model.cont_dim,
                "cat_dims": self.model.cat_dims,
                "emb_dim": self.model.emb_dim,
                "hidden_dim": self.model.hidden_dim,
                "num_layers": self.model.num_layers,
                "heads": self.model.heads,
                "time_dim": self.model.time_dim,
                "num_relations": self.model.num_relations,
                "use_gtan_risk": self.model.use_gtan_risk,
                "use_gtan_gate": self.model.use_gtan_gate,
                "use_beta_wavelet": self.model.use_beta_wavelet,
                "hetero_wavelet": self.model.hetero_wavelet,
                "use_causal_pl": self.model.use_causal_pl,
                "use_grl_adversary": False,  # stripped at inference
            },
            "model_state": {
                k: v.cpu() for k, v in self.model.state_dict().items() if not k.startswith("adversary.")
            },
            "protocp_config": (
                {
                    "emb_dim": self.protocp.emb_dim,
                    "num_fraud_protos": self.protocp.num_fraud_protos,
                    "num_norm_protos": self.protocp.num_norm_protos,
                    "deg_dim": self.protocp.deg_dim,
                    "motif_dim": self.protocp.motif_dim,
                    "diffusion_beta": self.protocp.diffusion_beta,
                }
                if self.protocp is not None
                else None
            ),
            "protocp_state": (
                {k: v.cpu() for k, v in self.protocp.state_dict().items()}
                if self.protocp is not None
                else None
            ),
            "scaler_mean": torch.tensor(self.scaler_mean, dtype=torch.float32),
            "scaler_scale": torch.tensor(self.scaler_scale, dtype=torch.float32),
            "cat_vocabs": self.cat_vocabs,
            "temperature": self.temperature,
            "decision_threshold": self.decision_threshold,
            "max_neighbors": self.ring.max_neighbors,
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)


def load_engine(bundle_path: str | Path, device: str = "auto") -> FraudEngine:
    """Load a self-contained inference bundle (.pt) with zero training dependencies."""
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    payload = torch.load(bundle_path, map_location=dev, weights_only=False)
    model = CausalWaveModel(**payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)

    protocp: ProtoCPWrapper | None = None
    if payload.get("protocp_config") is not None and payload.get("protocp_state") is not None:
        protocp = ProtoCPWrapper(**payload["protocp_config"])
        protocp.load_state_dict(payload["protocp_state"], strict=True)

    return FraudEngine(
        model=model,
        scaler_mean=payload["scaler_mean"],
        scaler_scale=payload["scaler_scale"],
        cat_vocabs=payload["cat_vocabs"],
        protocp=protocp,
        temperature=float(payload.get("temperature", 1.0)),
        decision_threshold=float(payload.get("decision_threshold", 0.5)),
        max_neighbors=int(payload.get("max_neighbors", 16)),
        device=dev,
    )
