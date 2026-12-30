"""Generate crisp, grounded README figures directly from outputs/clean_v2/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "outputs" / "clean_v2"
OUT_DIR = ROOT / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def make_hero_scoreboard() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    only_bce = load_json(CLEAN_DIR / "V2_catpl_only_bce.json")
    homo_bce = load_json(CLEAN_DIR / "V2_catpl_homo_bce.json")
    hb_bce = load_json(CLEAN_DIR / "V2_catpl_hb_bce.json")
    hb_wbce = load_json(CLEAN_DIR / "V2_catpl_hb_wbce.json")
    hb_focal = load_json(CLEAN_DIR / "V2_catpl_hb_focal.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Held-out S-FFSD benchmark comparison (AUPRC & AUROC)
    labels = [
        "CaT-GNN\n(Paper)",
        "HGB\n(Control)",
        "CaT-PL\n+ HB-Focal",
        "CaT-PL\n+ HB-WBCE",
        "CaT-PL\n+ Homo-BW",
        "CaT-PL\n+ HB-BCE",
        "CaT-PL\n(BCE)",
    ]
    auprc_vals = [
        0.6457,
        0.7505,
        hb_focal["summary"]["AUPRC"]["mean"],
        hb_wbce["summary"]["AUPRC"]["mean"],
        homo_bce["summary"]["AUPRC"]["mean"],
        hb_bce["summary"]["AUPRC"]["mean"],
        only_bce["summary"]["AUPRC"]["mean"],
    ]
    auroc_vals = [
        0.8281,
        0.8849,
        hb_focal["summary"]["AUROC"]["mean"],
        hb_wbce["summary"]["AUROC"]["mean"],
        homo_bce["summary"]["AUROC"]["mean"],
        hb_bce["summary"]["AUROC"]["mean"],
        only_bce["summary"]["AUROC"]["mean"],
    ]
    ens_auprc = [
        None, None,
        hb_focal["ensemble_5seed"]["AUPRC"],
        hb_wbce["ensemble_5seed"]["AUPRC"],
        homo_bce["ensemble_5seed"]["AUPRC"],
        hb_bce["ensemble_5seed"]["AUPRC"],
        only_bce["ensemble_5seed"]["AUPRC"],
    ]
    ens_auroc = [
        None, None,
        hb_focal["ensemble_5seed"]["AUROC"],
        hb_wbce["ensemble_5seed"]["AUROC"],
        homo_bce["ensemble_5seed"]["AUROC"],
        hb_bce["ensemble_5seed"]["AUROC"],
        only_bce["ensemble_5seed"]["AUROC"],
    ]

    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, auprc_vals, w, label="AUPRC (5-seed mean)", color="#2563eb", alpha=0.88)
    ax1.bar(x + w / 2, auroc_vals, w, label="AUROC (5-seed mean)", color="#0f766e", alpha=0.88)

    for i in range(len(labels)):
        if ens_auprc[i] is not None:
            ax1.scatter(i - w / 2, ens_auprc[i], color="#1e3a8a", marker="D", s=34, zorder=5,
                        label="5-seed ensemble" if i == 2 else None)
            ax1.scatter(i + w / 2, ens_auroc[i], color="#134e4a", marker="D", s=34, zorder=5)

    ax1.axhline(0.7505, color="#2563eb", linestyle="--", linewidth=0.9, alpha=0.45)
    ax1.axhline(0.8849, color="#0f766e", linestyle="--", linewidth=0.9, alpha=0.45)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0.55, 0.96)
    ax1.set_ylabel("Score (higher is better)", fontsize=9.5)
    ax1.set_title("S-FFSD Held-Out Test (55/25/20, Zero-Peek)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: ProtoCP Mondrian Fraud Coverage vs Set Size (Efficiency)
    points = [
        ("CF-GNN\n(Paper)", 1.47, 0.89, "#94a3b8", "o"),
        ("NCPNet\n(Paper)", 1.49, 0.93, "#64748b", "o"),
        ("ProtoCP\n(Paper)", 1.26, 0.96, "#d97706", "s"),
        ("Ours:\nCaT-PL BCE", only_bce["protocp_best"]["test"]["fraud_efficiency"], only_bce["protocp_best"]["test"]["fraud_coverage"], "#2563eb", "D"),
        ("Ours:\nHB-WBCE", hb_wbce["protocp_best"]["test"]["fraud_efficiency"], hb_wbce["protocp_best"]["test"]["fraud_coverage"], "#0f766e", "D"),
        ("Ours:\nHB-Focal", hb_focal["protocp_best"]["test"]["fraud_efficiency"], hb_focal["protocp_best"]["test"]["fraud_coverage"], "#16a34a", "D"),
    ]
    ax2.axhline(0.95, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Target coverage (1-α = 0.95)")
    for lbl, eff, cov, col, mk in points:
        ax2.scatter(eff, cov, color=col, marker=mk, s=95, zorder=5, edgecolors="#ffffff", linewidth=0.8)
        dx, dy = (0.02, -0.008) if "Focal" not in lbl else (0.02, -0.015)
        if "HB-WBCE" in lbl:
            dx, dy = 0.02, 0.004
        if "Paper" in lbl and "ProtoCP" in lbl:
            dx, dy = -0.09, 0.008
        ax2.annotate(lbl, (eff, cov), xytext=(eff + dx, cov + dy), fontsize=8, color="#1f2937")

    ax2.set_xlim(1.00, 1.62)
    ax2.set_ylim(0.87, 1.015)
    ax2.set_xlabel("Fraud Prediction Set Size (lower = tighter triage)", fontsize=9.5)
    ax2.set_ylabel("Fraud Coverage (higher is better)", fontsize=9.5)
    ax2.set_title("Conformal Triage Frontier (S-FFSD, α=0.05)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "hero_scoreboard.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_ablation_and_drift() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.4))
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Pre-fix vs Clean V2 (impact of the 3 zero-peek engineering fixes)
    names = ["CaT-PL\n(BCE)", "CaT-PL +\nHB-Focal", "CaT-PL +\nHB-BCE"]
    pre_files = ["V2_catpl_only_bce.json", "V2_catpl_hb_focal.json", "V2_catpl_hb_bce.json"]
    pre_vals = [load_json(ROOT / "outputs" / f)["summary"]["AUPRC"]["mean"] for f in pre_files]
    post_vals = [load_json(CLEAN_DIR / f)["summary"]["AUPRC"]["mean"] for f in pre_files]
    pre_std = [load_json(ROOT / "outputs" / f)["summary"]["AUPRC"]["std"] for f in pre_files]
    post_std = [load_json(CLEAN_DIR / f)["summary"]["AUPRC"]["std"] for f in pre_files]

    x = np.arange(len(names))
    w = 0.34
    ax1.bar(x - w / 2, pre_vals, w, yerr=pre_std, capsize=4, label="Before fixes (±7497σ, evicted Source)", color="#94a3b8", alpha=0.85)
    ax1.bar(x + w / 2, post_vals, w, yerr=post_std, capsize=4, label="After 3 zero-peek fixes", color="#2563eb", alpha=0.9)
    for i in range(len(names)):
        delta = post_vals[i] - pre_vals[i]
        ax1.text(i + w / 2, post_vals[i] + post_std[i] + 0.015, f"+{delta:.3f}", ha="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylim(0.40, 0.96)
    ax1.set_ylabel("Test AUPRC (5-seed mean ± std)", fontsize=9.5)
    ax1.set_title("Impact of Preprocessing, Quota & EMA Fixes", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Chronological drift coverage across W1-W3 (W4 has 0% fraud rows; annotate marginal cov)
    for fname, label, col in [
        ("V2_catpl_hb_wbce.json", "CaT-PL + HB-WBCE", "#0f766e"),
        ("V2_catpl_hb_focal.json", "CaT-PL + HB-Focal", "#16a34a"),
        ("V2_catpl_only_bce.json", "CaT-PL (BCE)", "#2563eb"),
    ]:
        j = load_json(CLEAN_DIR / fname)
        drift = j["protocp_best"]["drift_4w"]
        ws_f = [d["window"] for d in drift if d["fraud_rate"] > 0]
        fcovs = [d["fraud_coverage"] for d in drift if d["fraud_rate"] > 0]
        ax2.plot(ws_f, fcovs, marker="o", linewidth=2.0, color=col, label=label)
        # Plot marginal coverage marker at W4 (0% fraud)
        w4 = drift[-1]
        ax2.scatter([w4["window"]], [w4["marginal_coverage"]], marker="s", s=55, color=col, edgecolors="#ffffff", linewidth=0.7, zorder=5)

    ax2.axvline(3.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax2.text(4.0, 0.852, "Marginal\n(0% fraud)", ha="center", fontsize=7.5, color="#64748b")
    ax2.axhline(0.95, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75, label="Target (1-α = 0.95)")
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(["W1\n(17% fraud)", "W2\n(65% fraud)", "W3\n(77% fraud)", "W4\n(0% fraud)"], fontsize=8.5)
    ax2.set_ylim(0.82, 1.02)
    ax2.set_ylabel("Coverage (Fraud W1–W3, Marginal W4)", fontsize=9.5)
    ax2.set_title("4-Window Chronological Drift Coverage (Test Split)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "ablation_and_fixes.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_hero_scoreboard()
    make_ablation_and_drift()
    print("Generated:", sorted(p.name for p in OUT_DIR.glob("*.png")))
