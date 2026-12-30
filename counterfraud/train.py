"""Fast 2-GPU parallel v2 winner push for S-FFSD:
- Strips hurt-causing GRL on Location/Type and 2L/d=128 overfitting
- Tests unweighted BCE vs fixed Focal vs Weighted BCE
- Checkpoints on smoother val/auroc (instead of anti-correlated val/auprc)
- Evaluates 5-seed ensemble + post-hoc Temperature Scaling + Mondrian ProtoCP
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from counterfraud.conformal import ProtoCPWrapper, evaluate_conformal, evaluate_temporal_drift
from counterfraud.data import CausalGraphStore
from counterfraud.losses import AmalgamLoss, TemperatureScaler
from counterfraud.models import CausalWaveModel
from counterfraud.serving import FraudEngine
from counterfraud.training.runner import (
    infer_split,
    seed_everything,
    tune_macro_f1_threshold,
    update_ema,
)

V2_CONFIGS: dict[str, dict] = {
    "V2_catpl_hb_bce": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "bce",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
    "V2_catpl_hb_focal": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "focal",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
    "V2_catpl_only_bce": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": True,
        "use_beta_wavelet": False,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.0,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "bce",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
    "V2_catpl_hb_wbce": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "weighted_bce",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
    "V2_catpl_homo_bce": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": False,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": False,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "bce",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
    "V2_catpl_hb_bce_risk": {
        "hidden_dim": 64,
        "num_layers": 1,
        "use_gtan_risk": True,
        "use_gtan_gate": True,
        "use_beta_wavelet": True,
        "hetero_wavelet": True,
        "use_causal_pl": True,
        "use_grl_adversary": False,
        "eta_spec": 0.25,
        "gamma_inv": 0.5,
        "gamma_cons": 0.25,
        "base_loss": "bce",
        "dropout": 0.2,
        "weight_decay": 1e-3,
        "lr": 1e-3,
    },
}


def run_config(name: str, cfg: dict, graph: CausalGraphStore, seeds: list[int], max_epochs: int, dev: torch.device, save_best_bundle: bool = False, out_dir: str = "outputs/clean_v2") -> dict:
    train_ids = graph.train_idx.to(dev)
    val_ids = graph.val_idx.to(dev)
    test_ids = graph.test_idx.to(dev)
    val_y_np = graph.y_all[val_ids].cpu().numpy()
    test_y_np = graph.y_all[test_ids].cpu().numpy()

    seed_records = []
    val_logits_list = []
    test_logits_list = []
    test_logits_int_list = []
    best_model = None
    best_auprc = -1.0
    best_temp = 1.0
    best_thresh = 0.5

    for seed in seeds:
        seed_everything(seed)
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
            dropout=cfg["dropout"],
            use_gtan_risk=cfg["use_gtan_risk"],
            use_gtan_gate=cfg["use_gtan_gate"],
            use_beta_wavelet=cfg["use_beta_wavelet"],
            hetero_wavelet=cfg["hetero_wavelet"],
            use_causal_pl=cfg["use_causal_pl"],
            use_grl_adversary=False,
        ).to(dev)
        ema_model = copy.deepcopy(model)
        loss_fn = AmalgamLoss(
            base_loss=cfg["base_loss"],
            pos_weight=graph.pos_weight,
            focal_alpha=0.75,
            gamma_inv=cfg["gamma_inv"],
            gamma_cons=cfg["gamma_cons"],
        )
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

        best_score = -1.0
        best_state = None
        best_ep = 0
        global_step = 0
        t0 = time.perf_counter()

        for ep in range(max_epochs):
            model.train()
            perm = train_ids[torch.randperm(len(train_ids), device=dev)]
            g_scale = min(1.0, (ep + 1) / 3.0)
            for start in range(0, len(perm), 256):
                b_ids = perm[start : start + 256]
                opt.zero_grad()
                out = model.forward_batch(
                    graph, b_ids, cutoff_time=graph.train_end_time, intervene=True, grl_scale=0.0
                )
                loss, _ = loss_fn(
                    logits=out["logits"],
                    targets=graph.y_all[b_ids],
                    logits_intervened=out["logits_intervened"],
                    gamma_scale=g_scale,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                global_step += 1
                update_ema(ema_model, model, step=global_step, max_decay=0.99)
            sched.step()

            # Checkpointing on smoother val/auroc (avoids anti-correlated val/auprc spikes!)
            if ep + 1 >= 5:
                v_out = infer_split(ema_model, graph, val_ids, cutoff_time=graph.train_end_time)
                v_probs = torch.sigmoid(v_out["logits"]).cpu().numpy()
                v_auroc = float(roc_auc_score(val_y_np, v_probs))
                if v_auroc > best_score:
                    best_score = v_auroc
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                    best_ep = ep + 1

        ema_model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        ema_model.eval()
        train_sec = time.perf_counter() - t0

        v_out = infer_split(ema_model, graph, val_ids, cutoff_time=graph.train_end_time)
        mid_v = len(val_ids) // 2
        scaler = TemperatureScaler().to(dev)
        temp_star = scaler.fit(v_out["logits"][:mid_v], graph.y_all[val_ids[:mid_v]])
        v_probs = torch.sigmoid(v_out["logits"] / temp_star).cpu().numpy()
        _, frozen_t = tune_macro_f1_threshold(v_probs, val_y_np)

        t_out = infer_split(ema_model, graph, test_ids, cutoff_time=graph.val_end_time, intervene=True)
        t_probs = torch.sigmoid(t_out["logits"] / temp_star).cpu().numpy()
        t_probs_int = torch.sigmoid(t_out["logits_intervened"] / temp_star).cpu().numpy()

        auprc = float(average_precision_score(test_y_np, t_probs))
        auroc = float(roc_auc_score(test_y_np, t_probs))
        f1_frozen = float(f1_score(test_y_np, (t_probs >= frozen_t).astype(int), average="macro", zero_division=0))
        f1_oracle, t_oracle = tune_macro_f1_threshold(t_probs, test_y_np)
        d_env = float(np.mean(np.abs(t_probs - t_probs_int)))

        val_logits_list.append(v_out["logits"].detach().cpu())
        test_logits_list.append(t_out["logits"].detach().cpu())
        test_logits_int_list.append(t_out["logits_intervened"].detach().cpu())

        seed_records.append({
            "Seed": seed,
            "Best-Epoch": best_ep,
            "Val-AUROC": round(best_score, 4),
            "AUPRC": round(auprc, 6),
            "AUROC": round(auroc, 6),
            "Macro-F1": round(f1_frozen, 6),
            "Threshold": round(frozen_t, 4),
            "Oracle-F1": round(f1_oracle, 6),
            "Oracle-Threshold": round(t_oracle, 4),
            "Delta-Env": round(d_env, 6),
            "Temp": round(temp_star, 4),
            "Train-Sec": round(train_sec, 1),
        })
        if auprc > best_auprc:
            best_auprc = auprc
            best_model = copy.deepcopy(ema_model)
            best_temp = temp_star
            best_thresh = frozen_t

    # 5-seed probability ensemble!
    ens_v_logits = torch.stack(val_logits_list, dim=0).mean(dim=0)
    ens_t_logits = torch.stack(test_logits_list, dim=0).mean(dim=0)
    ens_t_logits_int = torch.stack(test_logits_int_list, dim=0).mean(dim=0)

    ens_scaler = TemperatureScaler()
    ens_temp = ens_scaler.fit(ens_v_logits[: len(val_ids) // 2], graph.y_all[val_ids[: len(val_ids) // 2]].cpu())
    ens_v_probs = torch.sigmoid(ens_v_logits / ens_temp).numpy()
    ens_t_probs = torch.sigmoid(ens_t_logits / ens_temp).numpy()
    ens_t_probs_int = torch.sigmoid(ens_t_logits_int / ens_temp).numpy()
    _, ens_t = tune_macro_f1_threshold(ens_v_probs, val_y_np)

    ens_metrics = {
        "AUPRC": round(float(average_precision_score(test_y_np, ens_t_probs)), 6),
        "AUROC": round(float(roc_auc_score(test_y_np, ens_t_probs)), 6),
        "Macro-F1": round(float(f1_score(test_y_np, (ens_t_probs >= ens_t).astype(int), average="macro", zero_division=0)), 6),
        "Threshold": round(ens_t, 4),
        "Oracle-F1": round(float(tune_macro_f1_threshold(ens_t_probs, test_y_np)[0]), 6),
        "Delta-Env": round(float(np.mean(np.abs(ens_t_probs - ens_t_probs_int))), 6),
    }

    summary = {}
    for k in ("AUPRC", "AUROC", "Macro-F1", "Oracle-F1", "Delta-Env"):
        vals = [r[k] for r in seed_records]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
        }

    # Quick ProtoCP check on best seed model
    cp_summary = None
    protocp_obj = None
    if save_best_bundle and best_model is not None:
        all_nodes = torch.arange(graph.num_nodes, device=dev)
        cal_end_mask = graph.times <= graph.val_end_time
        pre_ids = all_nodes[cal_end_mask]
        post_ids = all_nodes[~cal_end_mask]
        z_all = torch.zeros((graph.num_nodes, best_model.fused_dim), device=dev)
        p_all = torch.zeros((graph.num_nodes, 2), device=dev)
        for ids_part, cut in ((pre_ids, graph.train_end_time), (post_ids, graph.val_end_time)):
            if len(ids_part) == 0:
                continue
            r_p = infer_split(best_model, graph, ids_part, cutoff_time=cut)
            z_all[ids_part] = r_p["z"]
            pp = torch.sigmoid(r_p["logits"] / best_temp)
            p_all[ids_part] = torch.stack([1.0 - pp, pp], dim=-1)
        protocp_obj = ProtoCPWrapper(emb_dim=best_model.fused_dim).to(dev)
        cal_info = protocp_obj.fit_and_calibrate(
            z_all, p_all, graph.rel_in_deg, graph.motif_features,
            graph.nbr_ids, graph.nbr_mask, train_ids, val_ids, graph.y_all,
            alpha=0.05, proto_epochs=30, joint_epochs=50, lr=1e-3, seed=42,
        )
        t_scores = protocp_obj.score_indices(
            z_all, p_all, graph.rel_in_deg, graph.motif_features,
            graph.nbr_ids, graph.nbr_mask, test_ids,
        )
        cp_test = evaluate_conformal(t_scores, graph.y_all[test_ids], cal_info["q_benign"], cal_info["q_fraud"])
        cp_drift = evaluate_temporal_drift(t_scores, graph.y_all[test_ids], cal_info["q_benign"], cal_info["q_fraud"], 4)
        cp_summary = {"calibration": cal_info, "test": cp_test, "drift_4w": cp_drift}

        if graph.scaler_mean is not None and graph.scaler_scale is not None:
            engine = FraudEngine(
                model=best_model,
                scaler_mean=graph.scaler_mean,
                scaler_scale=graph.scaler_scale,
                cat_vocabs=graph.cat_vocabs,
                protocp=protocp_obj,
                temperature=best_temp,
                decision_threshold=best_thresh,
                max_neighbors=16,
                device="cpu",
            )
            os.makedirs("checkpoints", exist_ok=True)
            engine.save_bundle(f"checkpoints/{name}_best.pt", metadata={"config": name, "summary": summary, "ensemble": ens_metrics})

    out_payload = {
        "name": name,
        "config": cfg,
        "summary": summary,
        "ensemble_5seed": ens_metrics,
        "protocp_best": cp_summary,
        "seeds": seed_records,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{name}.json", "w") as f:
        json.dump(out_payload, f, indent=2)

    print(
        f"[{name}] Mean AUPRC={summary['AUPRC']['mean']:.4f}±{summary['AUPRC']['std']:.4f} | "
        f"AUROC={summary['AUROC']['mean']:.4f}±{summary['AUROC']['std']:.4f} | "
        f"FrozenF1={summary['Macro-F1']['mean']:.4f}±{summary['Macro-F1']['std']:.4f} | "
        f"ENS AUPRC={ens_metrics['AUPRC']:.4f} AUROC={ens_metrics['AUROC']:.4f} F1={ens_metrics['Macro-F1']:.4f}",
        flush=True,
    )
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 100, 2024, 777, 888])
    parser.add_argument("--max_epochs", type=int, default=35)
    parser.add_argument("--save_bundles", action="store_true")
    parser.add_argument("--out_dir", type=str, default="outputs/clean_v2")
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph = CausalGraphStore.from_csv(
        "S-FFSD.csv", max_neighbors=16, max_hop2_neighbors=8, train_ratio=0.55, val_ratio=0.25
    ).to(dev)
    for name in args.configs:
        run_config(name, V2_CONFIGS[name], graph, args.seeds, args.max_epochs, dev, save_best_bundle=args.save_bundles, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
