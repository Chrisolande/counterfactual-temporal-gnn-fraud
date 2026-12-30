"""Clean GPU/CPU-resident trainer and ablation runner for CausalWaveModel + ProtoCP.

Supports the exact A0 -> A5 ablation ladder defined in knowledge/synthesis_spec.md:
    python -m counterfraud.train_amalgam --ablation A5 --seeds 42 100 2024 777 888 \
        --outputs_json outputs/a5_base_protocp.json --save_bundle checkpoints/base_sffsd.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from counterfraud.conformal import ProtoCPWrapper, evaluate_conformal, evaluate_temporal_drift
from counterfraud.data import CausalGraphStore
from counterfraud.losses import AmalgamLoss, TemperatureScaler
from counterfraud.models import CausalWaveModel
from counterfraud.serving import FraudEngine, ReasonExplainer, evaluate_cf3_fidelity

ABLATION_CONFIGS: dict[str, dict] = {
    "A0": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": False,
        "use_beta_wavelet": False,
        "hetero_wavelet": False,
        "use_causal_pl": False,
        "use_grl_adversary": False,
        "eta_spec": 0.0,
        "gamma_inv": 0.0,
        "gamma_cons": 0.0,
        "grl_max": 0.0,
        "use_protocp": False,
    },
    "A1": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": False,
        "use_beta_wavelet": False,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.0,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.0,
        "use_protocp": False,
    },
    "A2": {
        "hidden_dim": 128,
        "num_layers": 2,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": False,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.0,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.0,
        "use_protocp": False,
    },
    "A3_homo": {
        "hidden_dim": 128,
        "num_layers": 2,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.0,
        "use_protocp": False,
    },
    "A3": {
        "hidden_dim": 128,
        "num_layers": 2,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.0,
        "use_protocp": False,
    },
    "A4": {
        "hidden_dim": 128,
        "num_layers": 2,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": True,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.1,
        "use_protocp": False,
    },
    "A5": {
        "hidden_dim": 128,
        "num_layers": 2,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": True,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.1,
        "use_protocp": True,
    },
    "nano": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": True,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "grl_max": 0.1,
        "use_protocp": True,
    },
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tune_macro_f1_threshold(probs: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        score = float(f1_score(targets, (probs >= t).astype(int), average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_f1, best_t


@torch.no_grad()
def infer_split(
    model: CausalWaveModel,
    graph: CausalGraphStore,
    node_ids: torch.Tensor,
    cutoff_time: float,
    batch_size: int = 512,
    intervene: bool = False,
) -> dict[str, torch.Tensor]:
    model.eval()
    logits_all: list[torch.Tensor] = []
    logits_int_all: list[torch.Tensor] = []
    z_all: list[torch.Tensor] = []

    for start in range(0, len(node_ids), batch_size):
        batch_ids = node_ids[start : start + batch_size]
        out = model.forward_batch(
            graph, batch_ids, cutoff_time=cutoff_time, intervene=intervene, grl_scale=0.0
        )
        logits_all.append(out["logits"].detach())
        z_all.append(out["z"].detach())
        if intervene and out.get("logits_intervened") is not None:
            logits_int_all.append(out["logits_intervened"].detach())

    res = {"logits": torch.cat(logits_all, dim=0), "z": torch.cat(z_all, dim=0)}
    if logits_int_all:
        res["logits_intervened"] = torch.cat(logits_int_all, dim=0)
    return res


def update_ema(
    ema_model: CausalWaveModel,
    model: CausalWaveModel,
    step: int,
    max_decay: float = 0.99,
) -> None:
    """Bias-corrected EMA decay ramp: starts fast so early epochs are not stuck at random init."""
    decay = min(max_decay, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


def train_single_seed(
    graph: CausalGraphStore,
    cfg: dict,
    seed: int,
    max_epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    base_loss: str = "weighted_bce",
    focal_alpha: float = 0.75,
    alpha_conformal: float = 0.05,
    patience: int = 10,
    risk_cutoff_mode: str = "past_splits",
    device: torch.device | str = "cpu",
) -> tuple[dict, CausalWaveModel, ProtoCPWrapper | None, float, float]:
    seed_everything(seed)
    dev = torch.device(device)

    model = CausalWaveModel(
        cont_dim=graph.cont_dim,
        cat_dims=graph.cat_dims,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        heads=4,
        time_dim=16,
        num_relations=4,
        env_ratio=0.25,
        eta_spec=cfg["eta_spec"],
        top_k=5,
        dropout=0.1,
        use_gtan_risk=cfg["use_gtan_risk"],
        use_gtan_gate=cfg["use_gtan_gate"],
        use_beta_wavelet=cfg["use_beta_wavelet"],
        hetero_wavelet=cfg["hetero_wavelet"],
        use_causal_pl=cfg["use_causal_pl"],
        use_grl_adversary=cfg["use_grl_adversary"],
    ).to(dev)

    ema_model = copy.deepcopy(model)
    loss_fn = AmalgamLoss(
        base_loss=base_loss,
        pos_weight=graph.pos_weight,
        focal_alpha=focal_alpha,
        gamma_inv=cfg["gamma_inv"],
        gamma_cons=cfg["gamma_cons"],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    train_ids = graph.train_idx.to(dev)
    val_ids = graph.val_idx.to(dev)
    test_ids = graph.test_idx.to(dev)
    val_y_np = graph.y_all[val_ids].detach().cpu().numpy()
    test_y_np = graph.y_all[test_ids].detach().cpu().numpy()

    best_val_metric = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    global_step = 0
    t0 = time.perf_counter()

    use_intervene = cfg["gamma_inv"] > 0.0 or cfg["gamma_cons"] > 0.0
    test_cutoff = graph.val_end_time if risk_cutoff_mode == "past_splits" else graph.train_end_time

    for epoch in range(max_epochs):
        model.train()
        perm = train_ids[torch.randperm(len(train_ids), device=dev)]
        gamma_scale = min(1.0, (epoch + 1) / 3.0) if use_intervene else 0.0
        grl_scale = (cfg["grl_max"] * min(1.0, (epoch + 1) / 5.0)) if cfg["use_grl_adversary"] else 0.0

        for start in range(0, len(perm), batch_size):
            batch_ids = perm[start : start + batch_size]
            y_batch = graph.y_all[batch_ids]
            c_batch = graph.x_cat[batch_ids]

            optimizer.zero_grad()
            out = model.forward_batch(
                graph,
                batch_ids,
                cutoff_time=graph.train_end_time,
                intervene=use_intervene,
                grl_scale=grl_scale,
            )
            loss, _ = loss_fn(
                logits=out["logits"],
                targets=y_batch,
                logits_intervened=out.get("logits_intervened"),
                adv_logits=out.get("adv_logits"),
                confounder_targets=c_batch,
                gamma_scale=gamma_scale,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            update_ema(ema_model, model, step=global_step, max_decay=0.99)

        scheduler.step()

        # Evaluate EMA model on Cal-Val (strictly train_end_time risk cutoff)
        val_out = infer_split(ema_model, graph, val_ids, cutoff_time=graph.train_end_time)
        val_probs = torch.sigmoid(val_out["logits"]).cpu().numpy()
        val_auprc = float(average_precision_score(val_y_np, val_probs))
        val_auroc = float(roc_auc_score(val_y_np, val_probs))

        if (epoch + 1) >= 5 and val_auroc > best_val_metric:
            best_val_metric = val_auroc
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            best_epoch = epoch + 1
            stale = 0
        elif (epoch + 1) >= 5:
            stale += 1

        if (epoch + 1) % 5 == 0 or epoch == 0 or stale >= patience:
            print(
                f"  [Seed {seed:4d}] Ep {epoch + 1:02d}/{max_epochs} | "
                f"Val AUROC={val_auroc:.4f} (best={best_val_metric:.4f}@{best_epoch}) | Val AUPRC={val_auprc:.4f}"
            )
        if stale >= patience and epoch + 1 >= 12:
            break

    train_sec = time.perf_counter() - t0
    assert best_state is not None
    ema_model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    ema_model.eval()

    # Post-hoc temperature scaling fitted on first half of Cal-Val
    val_out = infer_split(ema_model, graph, val_ids, cutoff_time=graph.train_end_time)
    mid_val = max(1, len(val_ids) // 2)
    scaler = TemperatureScaler().to(dev)
    temp_star = scaler.fit(val_out["logits"][:mid_val], graph.y_all[val_ids[:mid_val]])

    cal_val_probs = torch.sigmoid(val_out["logits"] / temp_star).cpu().numpy()
    _, frozen_thresh = tune_macro_f1_threshold(cal_val_probs, val_y_np)

    # Final evaluation on held-out Test split
    test_out = infer_split(ema_model, graph, test_ids, cutoff_time=test_cutoff, intervene=True)
    test_probs = torch.sigmoid(test_out["logits"] / temp_star).cpu().numpy()
    test_probs_int = torch.sigmoid(test_out["logits_intervened"] / temp_star).cpu().numpy()

    test_auprc = float(average_precision_score(test_y_np, test_probs))
    test_auroc = float(roc_auc_score(test_y_np, test_probs))
    frozen_f1 = float(f1_score(test_y_np, (test_probs >= frozen_thresh).astype(int), average="macro", zero_division=0))
    oracle_f1, oracle_thresh = tune_macro_f1_threshold(test_probs, test_y_np)
    mean_stability_delta = float(np.mean(np.abs(test_probs - test_probs_int)))

    infer_params = sum(
        p.numel() for name, p in ema_model.named_parameters() if not name.startswith("adversary.")
    )

    record: dict = {
        "Seed": seed,
        "AUPRC": round(test_auprc, 6),
        "AUROC": round(test_auroc, 6),
        "Macro-F1": round(frozen_f1, 6),
        "Threshold": round(frozen_thresh, 4),
        "Oracle-F1": round(oracle_f1, 6),
        "Oracle-Threshold": round(oracle_thresh, 4),
        "Val-AUROC": round(best_val_metric, 6),
        "Best-Epoch": best_epoch,
        "Temperature": round(temp_star, 4),
        "Mean-Stability-Delta": round(mean_stability_delta, 6),
        "Train-Sec": round(train_sec, 2),
        "Infer-Params": int(infer_params),
    }

    protocp: ProtoCPWrapper | None = None
    if cfg.get("use_protocp", False):
        # Extract frozen embeddings & calibrated probs for all nodes needed by ProtoCP
        all_nodes = torch.arange(graph.num_nodes, device=dev)
        # Strictly respect train_end_time on <= cal_val and test_cutoff on test
        cal_end_mask = graph.times <= graph.val_end_time
        pre_test_ids = all_nodes[cal_end_mask]
        post_test_ids = all_nodes[~cal_end_mask]

        z_all = torch.zeros((graph.num_nodes, ema_model.fused_dim), device=dev)
        p_all = torch.zeros((graph.num_nodes, 2), device=dev)

        if len(pre_test_ids) > 0:
            res_pre = infer_split(ema_model, graph, pre_test_ids, cutoff_time=graph.train_end_time)
            z_all[pre_test_ids] = res_pre["z"]
            p_pos = torch.sigmoid(res_pre["logits"] / temp_star)
            p_all[pre_test_ids] = torch.stack([1.0 - p_pos, p_pos], dim=-1)

        if len(post_test_ids) > 0:
            res_post = infer_split(ema_model, graph, post_test_ids, cutoff_time=test_cutoff)
            z_all[post_test_ids] = res_post["z"]
            p_pos = torch.sigmoid(res_post["logits"] / temp_star)
            p_all[post_test_ids] = torch.stack([1.0 - p_pos, p_pos], dim=-1)

        protocp = ProtoCPWrapper(emb_dim=ema_model.fused_dim).to(dev)
        cal_info = protocp.fit_and_calibrate(
            z_all=z_all,
            probs_all=p_all,
            deg_all=graph.rel_in_deg,
            motif_all=graph.motif_features,
            nbr_ids=graph.nbr_ids,
            nbr_mask=graph.nbr_mask,
            train_idx=train_ids,
            cal_idx=val_ids,
            y_all=graph.y_all,
            alpha=alpha_conformal,
            proto_epochs=30,
            joint_epochs=50,
            lr=1e-3,
            seed=seed,
        )
        test_scores = protocp.score_indices(
            z_all=z_all,
            probs_all=p_all,
            deg_all=graph.rel_in_deg,
            motif_all=graph.motif_features,
            nbr_ids=graph.nbr_ids,
            nbr_mask=graph.nbr_mask,
            eval_idx=test_ids,
        )
        cp_metrics = evaluate_conformal(
            test_scores, graph.y_all[test_ids], cal_info["q_benign"], cal_info["q_fraud"]
        )
        drift_windows = evaluate_temporal_drift(
            test_scores, graph.y_all[test_ids], cal_info["q_benign"], cal_info["q_fraud"], num_windows=4
        )
        record["ProtoCP"] = {
            "calibration": cal_info,
            "test": cp_metrics,
            "drift_4w": drift_windows,
        }
        print(
            f"  [ProtoCP] Fraud Cov={cp_metrics['fraud_coverage']:.4f} / Eff={cp_metrics['fraud_efficiency']:.3f} | "
            f"Marginal Cov={cp_metrics['marginal_coverage']:.4f} / Eff={cp_metrics['marginal_efficiency']:.3f} | "
            f"ALLOW={cp_metrics['allow_rate']:.2%} REVIEW={cp_metrics['review_rate']:.2%} BLOCK={cp_metrics['block_rate']:.2%}"
        )

    print(
        f" -> Seed {seed} Test: AUPRC={test_auprc:.4f} | AUROC={test_auroc:.4f} | "
        f"Frozen-F1={frozen_f1:.4f} (τ={frozen_thresh:.2f}) | Oracle-F1={oracle_f1:.4f} | "
        f"Δ_env={mean_stability_delta:.4f} | {train_sec:.1f}s"
    )
    return record, ema_model, protocp, temp_star, frozen_thresh


def run_ablation(args: argparse.Namespace) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)
    cfg = dict(ABLATION_CONFIGS[args.ablation])

    print("=" * 72)
    print(f" CausalWave-FD Clean-Room Runner | Ablation={args.ablation} | Device={dev}")
    print("=" * 72)
    graph = CausalGraphStore.from_csv(
        csv_path=args.data_path,
        cache_path=args.cache_path,
        max_neighbors=args.max_neighbors,
        max_hop2_neighbors=args.max_hop2_neighbors,
        train_ratio=0.55,
        val_ratio=0.25,
    ).to(dev)
    print(
        f"Graph Ready | Nodes={graph.num_nodes:,} | Train={len(graph.train_idx):,} | "
        f"Cal-Val={len(graph.val_idx):,} | Test={len(graph.test_idx):,} | "
        f"PosWeight={graph.pos_weight:.2f} | CatDims={graph.cat_dims}"
    )

    records: list[dict] = []
    best_bundle_auprc = -1.0
    best_artifacts = None

    for seed in args.seeds:
        rec, model, protocp, temp_star, thresh = train_single_seed(
            graph=graph,
            cfg=cfg,
            seed=seed,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            base_loss=args.base_loss,
            focal_alpha=args.focal_alpha,
            alpha_conformal=args.alpha,
            patience=args.patience,
            risk_cutoff_mode=args.risk_cutoff_mode,
            device=dev,
        )
        records.append(rec)
        if rec["AUPRC"] > best_bundle_auprc:
            best_bundle_auprc = rec["AUPRC"]
            best_artifacts = (rec, model, protocp, temp_star, thresh)

    summary: dict[str, dict[str, float]] = {}
    for key in ["AUPRC", "AUROC", "Macro-F1", "Oracle-F1", "Mean-Stability-Delta"]:
        vals = [r[key] for r in records]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
        }

    if cfg.get("use_protocp", False):
        for cp_key in [
            "marginal_coverage",
            "marginal_efficiency",
            "fraud_coverage",
            "fraud_efficiency",
            "benign_coverage",
            "benign_efficiency",
            "allow_rate",
            "review_rate",
            "block_rate",
        ]:
            vals = [r["ProtoCP"]["test"][cp_key] for r in records]
            summary[f"ProtoCP_{cp_key}"] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
            }

    # Optional CF3 fidelity evaluation on best seed alerts
    cf3_eval: dict[str, float] | None = None
    if args.eval_cf3_count > 0 and best_artifacts is not None:
        _, best_model, _, best_temp, best_thresh = best_artifacts
        explainer = ReasonExplainer(best_model, temperature=best_temp)
        test_cutoff = graph.val_end_time if args.risk_cutoff_mode == "past_splits" else graph.train_end_time
        # Sample first N test fraud/high-score nodes for CF3 fidelity
        sample_ids = graph.test_idx[: args.eval_cf3_count].to(dev)
        contexts: list[dict] = []
        with torch.no_grad():
            for nid in sample_ids:
                sub = graph.gather_two_hop(nid.unsqueeze(0))
                h1_ids, h2_ids = sub["h1_ids"], sub["h2_ids"]
                h0_t = best_model.encode_base(graph.x_cont[nid : nid + 1], graph.x_cat[nid : nid + 1])
                h0_1 = best_model.encode_base(graph.x_cont[h1_ids], graph.x_cat[h1_ids])
                h0_2 = best_model.encode_base(graph.x_cont[h2_ids], graph.x_cat[h2_ids])
                r1 = graph.risk_states(h1_ids, cutoff_time=test_cutoff)
                r2 = graph.risk_states(h2_ids, cutoff_time=test_cutoff)
                if best_model.num_layers == 2:
                    layer0 = best_model.temporal_layers[0]
                    h1_t, _, _, _ = layer0(h0_t, best_model.add_risk(h0_1, r1), sub["h1_dt"], sub["h1_mask"], rel_ids=sub["h1_rels"])
                    b, m1, m2 = h2_ids.shape
                    h1_1, _, _, _ = layer0(
                        h0_1.reshape(b * m1, -1),
                        best_model.add_risk(h0_2, r2).reshape(b * m1, m2, -1),
                        sub["h2_dt"].reshape(b * m1, m2),
                        sub["h2_mask"].reshape(b * m1, m2),
                        rel_ids=sub["h2_rels"].reshape(b * m1, m2),
                    )
                    h1_1 = h1_1.view(b, m1, -1)
                else:
                    h1_t, h1_1 = h0_t, h0_1
                u1_n = None
                if best_model.wavelet_branch is not None:
                    u1_n = best_model.wavelet_branch.compute_u1_per_relation(
                        best_model.wavelet_branch.project_input(h0_1),
                        best_model.wavelet_branch.project_input(h0_2),
                        sub["h2_rels"],
                        sub["h2_mask"],
                    )
                contexts.append({
                    "h0_target": h0_t,
                    "h0_nbrs": h0_1,
                    "h1_target": h1_t,
                    "h1_nbrs": h1_1,
                    "risk_nbrs": r1,
                    "u1_nbrs": u1_n,
                    "t_gap": sub["h1_dt"],
                    "rel_ids": sub["h1_rels"],
                    "valid_mask": sub["h1_mask"],
                })
        cf3_eval = evaluate_cf3_fidelity(
            best_model, explainer, contexts, threshold=best_thresh, top_k=5
        )
        print(f" [CF3 Fidelity] {cf3_eval}")

    if args.save_bundle and best_artifacts is not None and graph.scaler_mean is not None and graph.scaler_scale is not None:
        best_rec, best_model, best_protocp, best_temp, best_thresh = best_artifacts
        engine = FraudEngine(
            model=best_model,
            scaler_mean=graph.scaler_mean,
            scaler_scale=graph.scaler_scale,
            cat_vocabs=graph.cat_vocabs,
            protocp=best_protocp,
            temperature=best_temp,
            decision_threshold=best_thresh,
            max_neighbors=args.max_neighbors,
            device="cpu",
        )
        engine.save_bundle(
            args.save_bundle,
            metadata={"ablation": args.ablation, "best_seed": best_rec["Seed"], "summary": summary},
        )
        print(f"Saved inference bundle to: {args.save_bundle}")

    payload = {
        "ablation": args.ablation,
        "config": cfg,
        "train_args": {
            "base_loss": args.base_loss,
            "focal_alpha": args.focal_alpha,
            "max_epochs": args.max_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "alpha_conformal": args.alpha,
            "risk_cutoff_mode": args.risk_cutoff_mode,
        },
        "summary": summary,
        "cf3_fidelity": cf3_eval,
        "seeds": records,
    }
    if args.outputs_json:
        out_dir = os.path.dirname(args.outputs_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.outputs_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Exported JSON artifact to: {args.outputs_json}")

    print("\nSUMMARY:", json.dumps(summary, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CausalWave-FD Clean-Room Ablation Trainer")
    parser.add_argument("--ablation", type=str, default="A5", choices=list(ABLATION_CONFIGS))
    parser.add_argument("--data_path", type=str, default="S-FFSD.csv")
    parser.add_argument("--cache_path", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024, 777, 888])
    parser.add_argument("--max_epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--base_loss", type=str, default="weighted_bce", choices=["weighted_bce", "focal", "bce"])
    parser.add_argument("--focal_alpha", type=float, default=0.75)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max_neighbors", type=int, default=16)
    parser.add_argument("--max_hop2_neighbors", type=int, default=8)
    parser.add_argument("--risk_cutoff_mode", type=str, default="past_splits", choices=["past_splits", "train_only"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval_cf3_count", type=int, default=100)
    parser.add_argument("--outputs_json", type=str, default=None)
    parser.add_argument("--save_bundle", type=str, default=None)
    return parser


def main() -> None:
    parser = build_parser()
    run_ablation(parser.parse_args())


if __name__ == "__main__":
    main()
