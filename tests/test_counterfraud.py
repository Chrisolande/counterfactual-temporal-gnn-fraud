import pandas as pd
import torch

from counterfraud.data.features import build_features
from counterfraud.losses.focal import FocalLoss


def test_zero_future_edge_and_preprocessing_leakage(tmp_path):
    # Synthetic chronological dataset with same-timestamp ties and unseen test category
    rows = [
        {"Time": 1, "Source": "S1", "Target": "T1", "Amount": 10.0, "Location": "L1", "Type": "A", "Labels": 0},
        {"Time": 2, "Source": "S1", "Target": "T1", "Amount": 20.0, "Location": "L1", "Type": "A", "Labels": 1},
        {"Time": 2, "Source": "S1", "Target": "T1", "Amount": 30.0, "Location": "L1", "Type": "A", "Labels": 0},
        {"Time": 3, "Source": "S1", "Target": "T1", "Amount": 40.0, "Location": "L1", "Type": "A", "Labels": 0},
        {"Time": 4, "Source": "S1", "Target": "T1", "Amount": 50.0, "Location": "L1", "Type": "A", "Labels": 1},
        {"Time": 5, "Source": "S1", "Target": "T1", "Amount": 60.0, "Location": "L_NEW", "Type": "Z_NEW", "Labels": 0},
        {"Time": 6, "Source": "S1", "Target": "T1", "Amount": 70.0, "Location": "L1", "Type": "A", "Labels": 1},
        {"Time": 7, "Source": "S1", "Target": "T1", "Amount": 80.0, "Location": "L1", "Type": "A", "Labels": 0},
        {"Time": 8, "Source": "S1", "Target": "T1", "Amount": 90.0, "Location": "L1", "Type": "A", "Labels": 0},
        {"Time": 9, "Source": "S1", "Target": "T1", "Amount": 100.0, "Location": "L1", "Type": "A", "Labels": 1},
    ]
    csv_path = tmp_path / "synth.csv"
    cache_path = tmp_path / "synth.pt"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    data = build_features(str(csv_path), cache_path=str(cache_path), train_ratio=0.5)
    times = data["times"].numpy()

    # Every edge (neighbor -> node) must be strictly past: times[nbr] < times[i]
    for i, nbrs in enumerate(data["adj"]):
        for nbr, _rel in nbrs:
            assert times[nbr] < times[i], f"Non-causal edge {nbr} (t={times[nbr]}) -> {i} (t={times[i]})"

    # Unseen categories at test time must map to index 0 (<UNK>)
    assert int(data["X_cat"][5, 0]) == 0
    assert int(data["X_cat"][5, 1]) == 0


def test_focal_loss_positive_weight_polarity():
    fl = FocalLoss(alpha=0.75, gamma=2.0)
    logit = torch.tensor([0.0])
    loss_pos = fl(logit, torch.tensor([1.0]))
    loss_neg = fl(logit, torch.tensor([0.0]))
    # Minority fraud (y=1) must receive higher weight than benign (y=0)
    assert loss_pos.item() > loss_neg.item()
