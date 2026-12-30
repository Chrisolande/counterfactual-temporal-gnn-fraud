from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from counterfraud.data import build_features
from counterfraud.models import build_causal_wave_model
from counterfraud.serving import FraudEngine


def test_cli_list_info_and_score_smoke(tmp_path):
    rows = [
        {
            "Time": float(10 + i * 5),
            "Source": f"S{i % 4}",
            "Target": f"T{i % 3}",
            "Amount": float(20 + i * 10),
            "Location": f"L{i % 2}",
            "Type": "P0",
            "Labels": 1 if (i % 4 == 0) else 0,
        }
        for i in range(20)
    ]
    csv_path = tmp_path / "mini.csv"
    cache_path = tmp_path / "mini.pt"
    out_json = tmp_path / "alerts.json"
    bundle_path = tmp_path / "mini_bundle.pt"

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    data = build_features(str(csv_path), cache_path=str(cache_path), train_ratio=0.55)
    model = build_causal_wave_model("nano", cont_dim=data["cont_dim"], cat_dims=data["cat_dims"])
    engine = FraudEngine(
        model=model,
        scaler_mean=data["scaler_mean"],
        scaler_scale=data["scaler_scale"],
        cat_vocabs=data["cat_vocabs"],
        decision_threshold=0.5,
        max_neighbors=8,
    )
    engine.save_bundle(bundle_path, metadata={"tag": "smoke"})

    r_list = subprocess.run(
        [sys.executable, "-m", "counterfraud.cli", "list-models"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "catpl_only_bce" in r_list.stdout

    r_info = subprocess.run(
        [sys.executable, "-m", "counterfraud.cli", "info", str(bundle_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(r_info.stdout)
    assert info["backbone_params"] > 0

    subprocess.run(
        [
            sys.executable,
            "-m",
            "counterfraud.cli",
            "score",
            "-i",
            str(csv_path),
            "-o",
            str(out_json),
            "-m",
            str(bundle_path),
            "--explain",
            "all",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    scored = json.loads(out_json.read_text())
    assert scored["stats"]["n_scored"] == 20
    assert len(scored["predictions"]) == 20
