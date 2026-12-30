<h1 align="center">CounterFraud-GNN</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/Chrisolande/CounterFraud-GNN"><img src="https://img.shields.io/badge/Bundle-252%20KB-2563eb" alt="Bundle Size"></a>
  <a href="outputs/catpl_only_bce.json"><img src="https://img.shields.io/badge/Protocol-Zero--Peek%2055%2F25%2F20-0f766e" alt="Zero-Peek Protocol"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
</p>

<p align="center"><img src="assets/hero_scoreboard.png" alt="CounterFraud-GNN held-out chronological S-FFSD scoreboard and ProtoCP conformal triage trade-off" width="100%"></p>

Compact, strictly causal temporal GNN fraud scorer (`1L, d=64`, **`252 KB`** self-contained bundle) with prototype-based Mondrian conformal triage (`ALLOW` / `REVIEW` / `BLOCK`) and streaming Granger reason codes for **S-FFSD**. Ships with a zero-leakage chronological evaluation pipeline, `O(M)` ring-buffer inference, and no graph-database server needed at serving time.

| Model | AUPRC | AUROC | Val-Frozen F1 | Oracle F1 | ProtoCP F-Cov / Eff | Bundle | CPU Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`catpl_only_bce` (5-seed mean)** ([json](outputs/catpl_only_bce.json)) | **`0.7750 ± 0.1148`** | **`0.8896 ± 0.0511`** | **`0.7407 ± 0.1301`** | **`0.8373 ± 0.0457`** | `0.988 / 1.264` | **`252 KB`** | **`8.95 ms/tx`** |
| **`catpl_only_bce` (5-seed ens.)** ([json](outputs/catpl_only_bce.json)) | **`0.7856`** | **`0.9016`** | **`0.7806`** | **`0.8467`** | — | `5 × 252 KB` | — |
| `HistGBM(X_cont only)` control | `0.7505 ± 0.0115` | `0.8849 ± 0.0046` | — | — | — | — | — |
| `HistGBM(X_cont + Loc/Type)` control | `0.7241 ± 0.0109` | `0.8627 ± 0.0133` | — | — | — | — | — |
| `LogReg(X_cont, clip10)` control | `0.5476` | `0.7421` | — | — | — | — | — |
| *Prior TGAT baseline (S-FFSD, ref)* | *n/a* | *n/a* | *`0.7802`†* | *n/a* | *`0.96 / 1.26`* | — | — |
| *Prior CaT-GNN baseline (ref)*\* | *`0.6457 ± 0.0156`* | *`0.8281 ± 0.0054`* | *`0.7211 ± 0.0115`* | *n/a* | — | — | — |

All scores use strict **chronological `55 / 25 / 20` splits** on the `77,881`-row `S-FFSD.csv` (`16,303` train / `7,411` cal-val / `5,929` test; seeds `42, 100, 2024, 777, 888`; `p95 = 14.09 ms/tx`, `7.43 ms/alert` for Tier-1 explanations). Decision thresholds and conformal quantiles (`α = 0.05`) are calibrated strictly on `cal-val` and applied frozen on `test` with **zero test-set peeking**. † Reference omits backbone `± std`. \* Reported on a `130,840`-node S-FFSD variant (`2,950` fraud), not the `77,881`-row CSV.

## Install

```bash
pip install -e .
```

For tests and linting:

```bash
pip install -e ".[dev]"
```

## Use

### Python

```python
from counterfraud.serving import load_engine

engine = load_engine("checkpoints/catpl_only_bce.pt", device="cpu")
records, stats = engine.score("transactions.csv", explain="alerts", top_k_links=3)
```

### CLI

```bash
counterfraud list-models
counterfraud info catpl_only_bce
counterfraud score -i transactions.csv -o alerts.json -m catpl_only_bce --explain alerts
counterfraud eval -i S-FFSD.csv -m catpl_only_bce --outputs_json outputs/eval_best.json
```

Streams transactions chronologically through `CausalEntityRingBuffer`, attaching calibrated probability, Mondrian triage action (`ALLOW` / `REVIEW` / `BLOCK`), and Tier-1 Granger reason codes on alerts.

## Engineering & Root-Cause Fixes

<p align="center"><img src="assets/ablation_and_fixes.png" alt="Zero-peek engineering fixes, temporal drift coverage across test windows, and variance analysis" width="100%"></p>

### What makes it fast and small
- **Strict past-only `O(M)` streaming:** `CausalEntityRingBuffer` enforces `times[nbr] < times[i]` with balanced `(6 Source, 6 Target, 2 Location, 2 Type)` quotas, matching offline 2-hop extraction within `< 1e-4` in **`8.95 ms/tx`** on CPU.
- **Causal temporal layer + `CaT-PL`:** `Time2Vec` harmonic deltas, pre-dropout `alpha_raw` attention ranking, `GTAN` gated residual, and learnable convex mixup (`CaT-PL`) in a compact `1L, d=64` backbone (`252 KB` bundle).
- **Prototype Mondrian conformal triage (`ProtoCP`):** k-means++ prototypes (`M=15` benign / `N=10` fraud), 1-step diffusion (`β=0.5`), and split `50/50` cal-val quantiles achieving **`0.988`** fraud coverage (`1.264` avg set size) at `α = 0.05`.
- **Two-tier streaming explainer:** batched Tier-1 Granger link deltas (`stability_delta`) and optional Tier-2 recourse, audited by `CF³` fidelity (`fid+` / `fid-`).

### Notable zero-peek findings
- **Heavy-tail dollar stabilization:** raw `StandardScaler` on un-logged amounts produced `[-7,347, +7,497] σ` spikes on validation; switching to `signed_log1p` + `[-10, 10]` clipping eliminated gradient blow-ups.
- **Balanced neighbor quotas:** recency-only top-16 eviction left only `39.0%` of nodes with a `Source` neighbor; `[6, 6, 2, 2]` quotas raised `Source` retention to **`61.0%`** and `Target` to **`96.8%`**.
- **Bias-corrected EMA ramp:** fixed `EMA(0.995)` at `64` steps/epoch retained `20–72%` random-init weights; ramping with `min(0.99, (1+step)/(10+step))` fixed convergence without touching the test set.
- **Leakage & bug fixes:** eliminated `val == test` split aliasing, inverted `FocalLoss` polarity (`α: 0.25 → 0.75`), and post-dropout attention ranking in `CausalInspector`.

## Reproducing Training & Evaluation

```bash
# 1. Train & export the best 5-seed zero-peek model + ProtoCP bundle
python -m counterfraud.train \
  --configs V2_catpl_only_bce \
  --seeds 42 100 2024 777 888 \
  --max_epochs 35 --save_bundles \
  --out_dir outputs

# 2. Verify streaming evaluation on the held-out chronological test split
counterfraud eval -i S-FFSD.csv -m catpl_only_bce --outputs_json outputs/eval_best.json

# 3. Run unit tests & lint
pytest tests/ -q && ruff check counterfraud tests scripts/make_figures.py
```

## License

Code and shipped weights are released under the [MIT License](LICENSE).
