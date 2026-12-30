<h1 align="center">CounterFraud-GNN</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/Chrisolande/CounterFraud-GNN"><img src="https://img.shields.io/badge/Bundle-252%20KB-2563eb" alt="Bundle Size"></a>
  <a href="outputs/catpl_only_bce.json"><img src="https://img.shields.io/badge/Protocol-Zero--Peek%2055%2F25%2F20-0f766e" alt="Zero-Peek Protocol"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
</p>

<p align="center"><img src="assets/hero_scoreboard.png" alt="CounterFraud-GNN held-out chronological S-FFSD scoreboard and conformal triage trade-off" width="100%"></p>

This project scores financial transactions for fraud in real time using only past transaction history. Each transaction flows through a small temporal graph neural network (`1L, d=64`, `252 KB` bundle) that builds its neighborhood strictly from earlier events on the same sender, receiver, location, and payment type, then outputs a fraud probability, a triage decision (`ALLOW`, `REVIEW`, or `BLOCK`) calibrated with conformal prediction, and the top linked transactions behind each alert.

It ships as a self-contained Python package and CLI with no graph database required at inference time, benchmarked on the `77,881`-row **S-FFSD** dataset under a strict chronological `55 / 25 / 20` split.

| Model | AUPRC | AUROC | Val-Frozen F1 | Oracle F1 | Conformal F-Cov / Eff | Bundle | CPU Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`catpl_only_bce` (5-seed mean)** ([json](outputs/catpl_only_bce.json)) | **`0.7750 ± 0.1148`** | **`0.8896 ± 0.0511`** | **`0.7407 ± 0.1301`** | **`0.8373 ± 0.0457`** | `0.988 / 1.264` | **`252 KB`** | **`8.95 ms/tx`** |
| **`catpl_only_bce` (5-seed ens.)** ([json](outputs/catpl_only_bce.json)) | **`0.7856`** | **`0.9016`** | **`0.7806`** | **`0.8467`** | - | `5 × 252 KB` | - |
| `HistGBM(X_cont only)` control | `0.7505 ± 0.0115` | `0.8849 ± 0.0046` | - | - | - | - | - |
| `HistGBM(X_cont + Loc/Type)` control | `0.7241 ± 0.0109` | `0.8627 ± 0.0133` | - | - | - | - | - |
| `LogReg(X_cont, clip10)` control | `0.5476` | `0.7421` | - | - | - | - | - |
| *Prior TGAT baseline (S-FFSD, ref)* | *n/a* | *n/a* | *`0.7802`†* | *n/a* | *`0.96 / 1.26`* | - | - |
| *Prior CaT-GNN baseline (ref)*\* | *`0.6457 ± 0.0156`* | *`0.8281 ± 0.0054`* | *`0.7211 ± 0.0115`* | *n/a* | - | - | - |

All scores use strict **chronological `55 / 25 / 20` splits** on the `77,881`-row `S-FFSD.csv` (`16,303` train / `7,411` cal-val / `5,929` test; seeds `42, 100, 2024, 777, 888`; `p95 = 14.09 ms/tx`, `7.43 ms/alert`). Thresholds and conformal quantiles (`α = 0.05`) are calibrated strictly on `cal-val` and applied frozen on `test`. † Reference omits backbone `± std`. \* Reported on a `130,840`-node S-FFSD variant (`2,950` fraud), not the `77,881`-row CSV.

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

## Reproducing

```bash
# 1. Train & export the 5-seed model + conformal bundle
python -m counterfraud.train \
  --configs V2_catpl_only_bce \
  --seeds 42 100 2024 777 888 \
  --max_epochs 35 --save_bundles \
  --out_dir outputs

# 2. Evaluate on the held-out chronological test split
counterfraud eval -i S-FFSD.csv -m catpl_only_bce --outputs_json outputs/eval_best.json

# 3. Run unit tests & lint
pytest tests/ -q && ruff check counterfraud tests scripts/make_figures.py
```

## License

Code and shipped weights are released under the [MIT License](LICENSE).
