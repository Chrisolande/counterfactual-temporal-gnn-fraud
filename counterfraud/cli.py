"""User-facing CLI for scoring, inspecting, and evaluating fraud-detection bundles.

Examples:
    counterfraud list-models
    counterfraud info base_sffsd
    counterfraud score -i transactions.csv -o alerts.json -m checkpoints/base_sffsd.pt --explain alerts
    counterfraud eval -i S-FFSD.csv -m checkpoints/base_sffsd.pt --outputs_json outputs/eval_base.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from counterfraud.serving.engine import load_engine

KNOWN_MODELS = {
    "catpl_only_bce": {
        "path": "checkpoints/catpl_only_bce.pt",
        "description": "Best zero-peek model (252 KB, 1L d=64, CaT-PL + GTAN gate + BCE + ProtoCP)",
    },
}


def resolve_model_path(model_arg: str) -> Path:
    if model_arg in KNOWN_MODELS:
        return Path(KNOWN_MODELS[model_arg]["path"])
    return Path(model_arg)


def cmd_list_models() -> int:
    print("Available bundles:")
    for name, info in KNOWN_MODELS.items():
        exists = "ready" if Path(info["path"]).exists() else "missing"
        print(f"  - {name:12s} [{exists:7s}] {info['path']}  ({info['description']})")
    return 0


def cmd_info(model_arg: str) -> int:
    path = resolve_model_path(model_arg)
    if not path.exists():
        print(f"Error: bundle not found at {path}")
        return 1
    payload = torch.load(path, map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for v in payload["model_state"].values())
    n_cp = sum(v.numel() for v in payload["protocp_state"].values()) if payload.get("protocp_state") else 0
    summary = {
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "backbone_params": int(n_params),
        "protocp_params": int(n_cp),
        "temperature": round(float(payload.get("temperature", 1.0)), 4),
        "decision_threshold": round(float(payload.get("decision_threshold", 0.5)), 4),
        "max_neighbors": int(payload.get("max_neighbors", 16)),
        "model_config": payload.get("model_config", {}),
        "metadata": payload.get("metadata", {}),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    path = resolve_model_path(args.model)
    if not path.exists():
        print(f"Error: bundle not found at {path}")
        return 1
    engine = load_engine(path, device=args.device)
    records, stats = engine.score(
        args.input,
        explain=args.explain,
        top_k_links=args.top_k_links,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"stats": stats, "predictions": records}, f, indent=2)
    print(
        f"Scored {stats['n_scored']} transactions -> {out_path} | "
        f"mean={stats['mean_score_ms']:.3f} ms/tx, p95={stats['p95_score_ms']:.3f} ms/tx, "
        f"explained={stats['n_explained']} (mean={stats['mean_explain_ms']:.3f} ms/alert)"
    )
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    path = resolve_model_path(args.model)
    if not path.exists():
        print(f"Error: bundle not found at {path}")
        return 1
    engine = load_engine(path, device=args.device)
    df = pd.read_csv(args.input).sort_values("Time", kind="mergesort").reset_index(drop=True)
    labeled_mask = df["Labels"].isin([0, 1]).values
    labeled_positions = df.index[labeled_mask].to_numpy()
    train_end_pos = int(len(labeled_positions) * args.train_ratio)
    val_end_pos = int(len(labeled_positions) * (args.train_ratio + args.val_ratio))
    train_cutoff = float(df.loc[labeled_positions[train_end_pos - 1], "Time"])
    test_idx_set = set(int(i) for i in labeled_positions[val_end_pos:])

    # Stream chronologically while revealing confirmed labels ONLY for train rows
    y_true: list[int] = []
    y_prob: list[float] = []
    decisions: list[str] = []
    score_times_ms: list[float] = []
    import time

    for idx, row in df.iterrows():
        t0 = time.perf_counter()
        x_cont, x_cat = engine.extract_online_features(
            timestamp=float(row["Time"]),
            source=row["Source"],
            target=row["Target"],
            amount=float(row["Amount"]),
            location=row["Location"],
            tx_type=row["Type"],
        )
        res = engine.ring.ingest_and_score(
            tx_id=int(idx),
            timestamp=float(row["Time"]),
            entities=(row["Source"], row["Target"], row["Location"], row["Type"]),
            x_cont=x_cont,
            x_cat=x_cat,
            intervene=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lbl = int(row["Labels"])
        if lbl in (0, 1) and float(row["Time"]) <= train_cutoff:
            engine.update_label(int(idx), lbl)
        if int(idx) in test_idx_set:
            y_true.append(lbl)
            y_prob.append(float(res["risk_score"]))
            decisions.append(str(res["decision"]))
            score_times_ms.append(dt_ms)

    y_arr = pd.Series(y_true).to_numpy()
    p_arr = pd.Series(y_prob).to_numpy()
    n_test = len(y_arr)
    report = {
        "model": str(path),
        "n_test": int(n_test),
        "fraud_rate_test": round(float(y_arr.mean()), 4),
        "auprc": round(float(average_precision_score(y_arr, p_arr)), 6),
        "auroc": round(float(roc_auc_score(y_arr, p_arr)), 6),
        "f1_macro_threshold": round(
            float(f1_score(y_arr, (p_arr >= engine.decision_threshold).astype(int), average="macro", zero_division=0)),
            6,
        ),
        "decision_threshold": round(engine.decision_threshold, 4),
        "allow_rate": round(float(sum(d == "ALLOW" for d in decisions) / max(1, n_test)), 4),
        "review_rate": round(float(sum(d == "REVIEW" for d in decisions) / max(1, n_test)), 4),
        "block_rate": round(float(sum(d == "BLOCK" for d in decisions) / max(1, n_test)), 4),
        "mean_score_ms": round(float(sum(score_times_ms) / max(1, len(score_times_ms))), 3),
    }
    print(json.dumps(report, indent=2))
    if args.outputs_json:
        out_path = Path(args.outputs_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="counterfraud",
        description="Streaming causal temporal GNN fraud scoring & conformal triage CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="List known model bundles")

    p_info = sub.add_parser("info", help="Inspect bundle metadata and parameter counts")
    p_info.add_argument("model", help="Bundle alias or path to .pt file")

    p_score = sub.add_parser("score", help="Score a transaction CSV chronologically")
    p_score.add_argument("-i", "--input", required=True, help="Input transactions CSV")
    p_score.add_argument("-o", "--output", required=True, help="Output JSON path")
    p_score.add_argument("-m", "--model", required=True, help="Bundle alias or path to .pt file")
    p_score.add_argument("--explain", choices=["none", "alerts", "all"], default="alerts")
    p_score.add_argument("--top-k-links", type=int, default=5)
    p_score.add_argument("--device", default="auto")

    p_eval = sub.add_parser("eval", help="Run leakage-free chronological streaming evaluation")
    p_eval.add_argument("-i", "--input", required=True, help="Input S-FFSD CSV")
    p_eval.add_argument("-m", "--model", required=True, help="Bundle alias or path to .pt file")
    p_eval.add_argument("--train-ratio", type=float, default=0.55)
    p_eval.add_argument("--val-ratio", type=float, default=0.25)
    p_eval.add_argument("--outputs-json", default=None)
    p_eval.add_argument("--device", default="auto")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "list-models":
        raise SystemExit(cmd_list_models())
    if args.cmd == "info":
        raise SystemExit(cmd_info(args.model))
    if args.cmd == "score":
        raise SystemExit(cmd_score(args))
    if args.cmd == "eval":
        raise SystemExit(cmd_eval(args))


if __name__ == "__main__":
    main()
