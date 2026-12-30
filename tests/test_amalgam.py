from __future__ import annotations

import pandas as pd
import torch

from counterfraud.causal import (
    ConfounderAdversary,
    LearnableCausalIntervener,
    SpectralGuidedInspector,
)
from counterfraud.conformal import ProtoCPWrapper, evaluate_conformal, map_set_to_decision
from counterfraud.data import CausalGraphStore, build_features
from counterfraud.layers import CausalBetaWaveletBranch
from counterfraud.losses import AmalgamLoss, TemperatureScaler
from counterfraud.models import build_causal_wave_model
from counterfraud.serving import (
    CausalEntityRingBuffer,
    FraudEngine,
    ReasonExplainer,
    evaluate_cf3_fidelity,
    load_engine,
)


def make_synthetic_csv(tmp_path, n_rows: int = 80):
    rows = []
    for i in range(n_rows):
        rows.append({
            "Time": float(10 + i * 5),
            "Source": f"S{i % 6}",
            "Target": f"T{i % 4}",
            "Amount": float(10.0 + (i % 7) * 25.0),
            "Location": f"L{i % 3}" if i < int(n_rows * 0.7) else "L_UNSEEN",
            "Type": f"P{i % 2}",
            "Labels": 2 if (i % 5 == 0) else (1 if (i % 4 == 0) else 0),
        })
    csv_path = tmp_path / "synth_sffsd.csv"
    cache_path = tmp_path / "synth_sffsd.pt"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, cache_path, pd.DataFrame(rows)


def test_causal_beta_wavelet_homo_and_hetero_isolated_node():
    torch.manual_seed(0)
    b, m1, m2, d = 4, 6, 4, 32
    h_t = torch.randn(b, d)
    h_1 = torch.randn(b, m1, d)
    h_2 = torch.randn(b, m1, m2, d)
    r_1 = torch.randint(0, 4, (b, m1))
    r_2 = torch.randint(0, 4, (b, m1, m2))
    m_1 = torch.ones(b, m1, dtype=torch.bool)
    m_2 = torch.ones(b, m1, m2, dtype=torch.bool)
    # Row 0 is completely isolated (degree 0)
    m_1[0] = False

    for hetero in (False, True):
        bw = CausalBetaWaveletBranch(hidden_dim=d, num_relations=4, hetero=hetero)
        bw.eval()
        out_2hop, u1_t = bw.forward_two_hop(h_t, h_1, h_2, r_1, m_1, r_2, m_2)
        assert out_2hop.shape == (b, d)
        assert torch.isfinite(out_2hop).all()
        # Isolated row: U1 == X and U2 == X -> band-pass and high-pass must be exact 0!
        x0 = bw.project_input(h_t[0:1])
        bands0 = bw.beta_wavelet_bands(x0, x0, x0)
        assert torch.allclose(bands0[:, d:], torch.zeros(1, 2 * d), atol=1e-6)
        assert u1_t.shape[0] == b


def test_grl_reverses_gradient_sign():
    adv = ConfounderAdversary(in_dim=32, cat_dims=[5, 4], dropout=0.0)
    adv.eval()
    z_a = torch.randn(8, 32, requires_grad=True)
    z_b = z_a.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 4, (8,))

    # Positive GRL scale vs negative scale should produce opposite gradients on z
    logits_pos = adv(z_a, grl_scale=0.5)[1]
    loss_pos = torch.nn.functional.cross_entropy(logits_pos, targets)
    loss_pos.backward()

    logits_neg = adv(z_b, grl_scale=-0.5)[1]
    loss_neg = torch.nn.functional.cross_entropy(logits_neg, targets)
    loss_neg.backward()

    assert torch.allclose(z_a.grad, -z_b.grad, atol=1e-5)


def test_spectral_inspector_and_learnable_pl_intervener():
    torch.manual_seed(7)
    n, m, h, d = 6, 8, 4, 32
    inspector = SpectralGuidedInspector(env_ratio=0.25, eta_spec=0.25)
    intervener = LearnableCausalIntervener(hidden_dim=d, heads=h, top_k=3, mode="pl")

    alpha = torch.softmax(torch.randn(n, m, h), dim=1)
    mask = torch.ones(n, m, dtype=torch.bool)
    mask[:, 6:] = False
    h_t = torch.randn(n, d)
    h_n = torch.randn(n, m, d)
    values = torch.randn(n, m, h, d // h, requires_grad=True)

    env_mask, causal_mask, importance = inspector(alpha, mask, h_target=h_t, h_neighbor=h_n)
    assert torch.all((env_mask | causal_mask) == mask)
    assert not torch.any(env_mask & causal_mask)

    v_int, self_w = intervener(values, importance, env_mask, causal_mask)
    assert v_int.shape == values.shape
    assert self_w.shape == (n, m)
    # Causal & invalid slots remain untouched
    assert torch.allclose(v_int[~env_mask], values[~env_mask])
    # Learnable PL weights receive gradients
    v_int.sum().backward()
    assert intervener.mix_proj.weight.grad is not None
    assert intervener.mix_proj.weight.grad.abs().sum().item() > 0


def test_zero_label_leakage_and_all_presets_forward_backward(tmp_path):
    csv_path, cache_path, _ = make_synthetic_csv(tmp_path, n_rows=80)
    graph = CausalGraphStore.from_csv(str(csv_path), cache_path=str(cache_path), max_neighbors=8, max_hop2_neighbors=8)

    # Verify strict risk-state anti-leakage
    all_ids = torch.arange(graph.num_nodes)
    center_risk = graph.risk_states(all_ids, cutoff_time=graph.val_end_time, mask_all=True)
    assert torch.all(center_risk == 2)

    nbr_risk = graph.risk_states(all_ids, cutoff_time=graph.train_end_time, mask_all=False)
    future_mask = graph.times > graph.train_end_time
    unlabeled_mask = graph.y_all == 2
    assert torch.all(nbr_risk[future_mask] == 2)
    assert torch.all(nbr_risk[unlabeled_mask] == 2)

    # Verify all 3 presets train & backprop cleanly
    batch_ids = graph.train_idx[:12]
    loss_fn = AmalgamLoss(base_loss="weighted_bce", pos_weight=graph.pos_weight)
    for preset in ("nano", "base_homo", "base"):
        model = build_causal_wave_model(preset, cont_dim=graph.cont_dim, cat_dims=graph.cat_dims)
        out = model.forward_batch(
            graph, batch_ids, cutoff_time=graph.train_end_time, intervene=True, grl_scale=0.1
        )
        assert out["logits"].shape == (len(batch_ids),)
        assert out["logits_intervened"].shape == (len(batch_ids),)
        assert out["adv_logits"] is not None
        loss, comps = loss_fn(
            logits=out["logits"],
            targets=graph.y_all[batch_ids],
            logits_intervened=out["logits_intervened"],
            adv_logits=out["adv_logits"],
            confounder_targets=graph.x_cat[batch_ids],
            gamma_scale=1.0,
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert "total_loss" in comps


def test_ring_buffer_streaming_matches_offline_two_hop_exact(tmp_path):
    """Critical equivalence test: online O(M) CausalEntityRingBuffer == offline 2-hop forward_batch."""
    torch.manual_seed(123)
    csv_path, cache_path, df = make_synthetic_csv(tmp_path, n_rows=40)
    data = build_features(str(csv_path), cache_path=str(cache_path), train_ratio=0.55)
    # Match hop-2 fanout to max_neighbors so offline & online see the exact same 2-hop tree
    graph = CausalGraphStore(data, max_neighbors=8, max_hop2_neighbors=8, train_ratio=0.55, val_ratio=0.25)

    model = build_causal_wave_model("base", cont_dim=graph.cont_dim, cat_dims=graph.cat_dims)
    model.eval()

    # Stream all 40 chronological transactions through CausalEntityRingBuffer with train labels revealed
    # only for transactions <= train_end_time (matching cutoff_time=train_end_time)
    ring = CausalEntityRingBuffer(
        model=model, protocp=None, temperature=1.0, max_per_relation=10, max_neighbors=8
    )
    df_sorted = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    online_logits = []
    for idx in range(len(df_sorted)):
        row = df_sorted.iloc[idx]
        res = ring.ingest_and_score(
            tx_id=idx,
            timestamp=float(row["Time"]),
            entities=(row["Source"], row["Target"], row["Location"], row["Type"]),
            x_cont=graph.x_cont[idx],
            x_cat=graph.x_cat[idx],
            intervene=False,
        )
        online_logits.append(res["logit"])
        # Reveal label after scoring if it belongs to train window (simulating past confirmed label)
        y_val = int(graph.y_all[idx].item())
        if y_val in (0, 1) and float(graph.times[idx].item()) <= graph.train_end_time:
            ring.update_label(idx, y_val)

    # Compare against offline forward_batch on all post-train nodes (where all <=train labels are revealed)
    check_ids = torch.where(graph.times > graph.train_end_time)[0]
    with torch.no_grad():
        off_out = model.forward_batch(
            graph, check_ids, cutoff_time=graph.train_end_time, intervene=False
        )
    off_logits = off_out["logits"]
    on_logits = torch.tensor([online_logits[int(i.item())] for i in check_ids], dtype=torch.float32)

    max_diff = float((off_logits - on_logits).abs().max().item())
    assert max_diff < 1e-4, f"Ring buffer diverged from offline 2-hop by {max_diff}"


def test_protocp_conformal_monotonicity_and_triage():
    torch.manual_seed(42)
    n_total, d, m = 240, 32, 6
    y_all = torch.randint(0, 2, (n_total,))
    # Separable synthetic embeddings + calibrated probabilities
    z_all = torch.randn(n_total, d) * 0.5 + y_all.float().unsqueeze(-1) * 1.2
    p_pos = torch.sigmoid((y_all.float() - 0.5) * 3.0 + torch.randn(n_total) * 0.7)
    probs_all = torch.stack([1.0 - p_pos, p_pos], dim=-1)
    deg_all = torch.rand(n_total, 4) * 5.0
    motif_all = torch.rand(n_total, 2)
    nbr_ids = torch.randint(0, n_total, (n_total, m))
    nbr_mask = torch.ones(n_total, m, dtype=torch.bool)

    train_idx = torch.arange(0, 120)
    cal_idx = torch.arange(120, 180)
    test_idx = torch.arange(180, 240)

    cp = ProtoCPWrapper(emb_dim=d, num_fraud_protos=5, num_norm_protos=4)
    cp.fit_and_calibrate(
        z_all, probs_all, deg_all, motif_all, nbr_ids, nbr_mask,
        train_idx, cal_idx, y_all, alpha=0.05, proto_epochs=5, joint_epochs=10,
    )
    scores_cal = cp.score_indices(z_all, probs_all, deg_all, motif_all, nbr_ids, nbr_mask, cal_idx[30:])
    scores_test = cp.score_indices(z_all, probs_all, deg_all, motif_all, nbr_ids, nbr_mask, test_idx)

    # Monotonicity: larger alpha -> smaller quantiles -> smaller or equal average set size
    effs = []
    for alpha in (0.05, 0.15, 0.30):
        q0, q1 = cp.mondrian_quantiles(scores_cal, y_all[cal_idx[30:]], alpha=alpha)
        metrics = evaluate_conformal(scores_test, y_all[test_idx], q0, q1)
        effs.append(metrics["marginal_efficiency"])
        assert 0.0 <= metrics["allow_rate"] + metrics["review_rate"] + metrics["block_rate"] <= 1.0001

    assert effs[0] >= effs[1] - 0.05
    assert map_set_to_decision([0]) == "ALLOW"
    assert map_set_to_decision([1]) == "BLOCK"
    assert map_set_to_decision([0, 1]) == "REVIEW"
    assert map_set_to_decision([]) == "REVIEW"


def test_engine_save_load_score_and_reason_explainer_cf3(tmp_path):
    torch.manual_seed(99)
    csv_path, cache_path, df = make_synthetic_csv(tmp_path, n_rows=30)
    data = build_features(str(csv_path), cache_path=str(cache_path), train_ratio=0.55)
    model = build_causal_wave_model("nano", cont_dim=data["cont_dim"], cat_dims=data["cat_dims"])

    scaler = TemperatureScaler()
    temp = scaler.fit(torch.randn(20), torch.randint(0, 2, (20,)).float())
    assert temp > 0.0

    engine = FraudEngine(
        model=model,
        scaler_mean=data["scaler_mean"],
        scaler_scale=data["scaler_scale"],
        cat_vocabs=data["cat_vocabs"],
        protocp=None,
        temperature=temp,
        decision_threshold=0.45,
        max_neighbors=8,
    )
    bundle_path = tmp_path / "nano_bundle.pt"
    engine.save_bundle(bundle_path)
    loaded = load_engine(bundle_path, device="cpu")

    records, stats = loaded.score(df, explain="all", top_k_links=3)
    assert len(records) == len(df)
    assert stats["n_scored"] == len(df)
    assert "stability_delta" in records[-1]
    assert "top_causal_links" in records[-1]

    # Verify CF3 fidelity helper & Tier-2 recourse run cleanly
    ctx = loaded.ring.ingest_and_score(
        tx_id="tx_extra",
        timestamp=float(df["Time"].max() + 10.0),
        entities=("S0", "T0", "L0", "P0"),
        x_cont=data["X_cont"][-1],
        x_cat=data["X_cat"][-1],
        intervene=True,
        return_context=True,
    )["context"]
    explainer = ReasonExplainer(loaded.model, temperature=loaded.temperature)
    cf3 = evaluate_cf3_fidelity(loaded.model, explainer, [ctx], threshold=0.5, top_k=3)
    assert set(cf3.keys()) == {"fid_plus", "fid_minus", "charact", "n_explained"}

    recourse = explainer.explain_recourse_tier2(
        x_target_cont=data["X_cont"][-1:].clone(),
        x_target_cat=data["X_cat"][-1:].clone(),
        h0_nbrs=ctx["h0_nbrs"],
        h1_nbrs=ctx["h1_nbrs"],
        risk_nbrs=ctx["risk_nbrs"],
        u1_nbrs=ctx["u1_nbrs"],
        t_gap=ctx["t_gap"],
        rel_ids=ctx["rel_ids"],
        valid_mask=ctx["valid_mask"],
        steps=10,
    )
    assert "l2_distance" in recourse and "l0_changed_features" in recourse
