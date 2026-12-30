import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def transform_raw_features(fe_matrix: np.ndarray) -> np.ndarray:
    """Signed log1p compression for heavy-tailed financial features (train/inference shared)."""
    return np.sign(fe_matrix) * np.log1p(np.abs(fe_matrix))


def select_balanced_neighbors(
    deduped_sorted: list[tuple[int, int]],
    max_neighbors: int = 16,
    quotas: tuple[int, int, int, int] = (6, 6, 2, 2),
) -> list[tuple[int, int]]:
    """Select up to max_neighbors using per-relation quotas + recency backfill.

    Prevents high-frequency Location/Type strangers from evicting cardholder Source
    and merchant Target history.
    """
    if len(deduped_sorted) <= max_neighbors:
        return deduped_sorted
    counts = [0, 0, 0, 0]
    selected: list[tuple[int, int]] = []
    leftovers: list[tuple[int, int]] = []
    for item in deduped_sorted:
        _, rel = item
        if 0 <= rel < len(quotas) and counts[rel] < quotas[rel]:
            counts[rel] += 1
            selected.append(item)
        else:
            leftovers.append(item)
    if len(selected) < max_neighbors:
        selected.extend(leftovers[: max_neighbors - len(selected)])
    return selected[:max_neighbors]


def build_features(
    csv_path: str,
    cache_path: str | None = None,
    train_ratio: float = 0.55,
) -> dict:
    """Extract strictly causal 122-dim temporal features and past-only relational adjacency.

    All learned preprocessing (signed_log1p + StandardScaler + [-10, 10] clip and categorical
    vocabularies) is fit exclusively on transactions with timestamp <= train_end_time to
    prevent future leakage. Category index 0 is reserved for <UNK>.
    """
    if cache_path is None:
        ratio_tag = f"{int(round(train_ratio * 100)):02d}"
        cache_path = f"sffsd_causal_v2_tr{ratio_tag}.pt"

    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=False)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}.")

    df = pd.read_csv(csv_path).sort_values("Time", kind="mergesort").reset_index(drop=True)
    num_nodes = len(df)
    times_raw = df["Time"].values.astype(np.float64)
    amts = df["Amount"].values.astype(np.float32)

    labeled_indices = np.where(df["Labels"].isin([0, 1]).values)[0]
    train_end_pos = max(1, int(len(labeled_indices) * train_ratio))
    train_end_node = int(labeled_indices[train_end_pos - 1])
    train_end_time = float(times_raw[train_end_node])
    train_time_mask = times_raw <= train_end_time

    time_spans = [2, 3, 5, 15, 20, 50, 100, 150, 200, 300, 864, 2590, 5100, 10000, 24000]
    num_spans = len(time_spans)

    fe_matrix = np.zeros((num_nodes, num_spans * 8 + 2), dtype=np.float32)
    fe_matrix[:, 0] = amts
    fe_matrix[:, 1] = np.log1p(np.maximum(0.0, amts))

    tgt_codes = pd.factorize(df["Target"])[0]
    loc_codes = pd.factorize(df["Location"])[0]
    type_codes = pd.factorize(df["Type"])[0]

    source_to_indices: dict[object, list[int]] = defaultdict(list)
    for idx, s in enumerate(df["Source"].values):
        source_to_indices[s].append(idx)

    # Strictly causal multi-window statistical features (past + current transaction only)
    for idxs in source_to_indices.values():
        if len(idxs) == 1:
            i = idxs[0]
            amt_i = amts[i]
            for s_idx in range(num_spans):
                base_col = 2 + s_idx * 8
                fe_matrix[i, base_col + 0] = amt_i
                fe_matrix[i, base_col + 1] = amt_i
                fe_matrix[i, base_col + 2] = 0.0
                fe_matrix[i, base_col + 3] = 0.0
                fe_matrix[i, base_col + 4] = 1.0
                fe_matrix[i, base_col + 5] = 1.0
                fe_matrix[i, base_col + 6] = 1.0
                fe_matrix[i, base_col + 7] = 1.0
        else:
            idxs_arr = np.array(idxs, dtype=np.int32)
            group_times = times_raw[idxs_arr]
            group_amts = amts[idxs_arr]
            group_tgts = tgt_codes[idxs_arr]
            group_locs = loc_codes[idxs_arr]
            group_types = type_codes[idxs_arr]
            m = len(idxs_arr)

            for s_idx, length in enumerate(time_spans):
                base_col = 2 + s_idx * 8
                left_bounds = np.searchsorted(group_times, group_times - length, side="left")
                for pos in range(m):
                    orig_idx = idxs_arr[pos]
                    lb = left_bounds[pos]
                    window_amts = group_amts[lb : pos + 1]
                    cnt = len(window_amts)
                    tot = float(np.sum(window_amts))
                    avg = tot / cnt
                    std = float(np.std(window_amts)) if cnt > 1 else 0.0
                    bias = float(group_amts[pos] - avg)

                    num_tgt = float(len(np.unique(group_tgts[lb : pos + 1])))
                    num_loc = float(len(np.unique(group_locs[lb : pos + 1])))
                    num_type = float(len(np.unique(group_types[lb : pos + 1])))

                    fe_matrix[orig_idx, base_col + 0] = avg
                    fe_matrix[orig_idx, base_col + 1] = tot
                    fe_matrix[orig_idx, base_col + 2] = std
                    fe_matrix[orig_idx, base_col + 3] = bias
                    fe_matrix[orig_idx, base_col + 4] = float(cnt)
                    fe_matrix[orig_idx, base_col + 5] = num_tgt
                    fe_matrix[orig_idx, base_col + 6] = num_loc
                    fe_matrix[orig_idx, base_col + 7] = num_type

    # Compress heavy-tailed dollar features, then fit StandardScaler ONLY on training window
    fe_compressed = transform_raw_features(fe_matrix)
    scaler = StandardScaler()
    scaler.fit(fe_compressed[train_time_mask])
    scaled_cont = np.clip(scaler.transform(fe_compressed), -10.0, 10.0).astype(np.float32)

    # Fit categorical vocabularies ONLY on training-window transactions; index 0 = <UNK>
    cat_cols = ["Location", "Type"]
    cat_dims: list[int] = []
    encoded_cats: list[np.ndarray] = []
    cat_vocabs: dict[str, dict[str, int]] = {}

    for col in cat_cols:
        values = df[col].astype(str).values
        train_uniques = sorted(set(values[train_time_mask]))
        vocab = {val: idx + 1 for idx, val in enumerate(train_uniques)}
        encoded = np.array([vocab.get(val, 0) for val in values], dtype=np.int64)
        cat_vocabs[col] = vocab
        cat_dims.append(len(train_uniques) + 1)
        encoded_cats.append(encoded)

    x_cat_np = np.stack(encoded_cats, axis=1)

    # Construct strictly past-only (t_p < t_i) temporal multi-relational edges
    adj_list: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    pair = ["Source", "Target", "Location", "Type"]
    for rel_id, column in enumerate(pair):
        entity_to_txs: dict[object, list[int]] = defaultdict(list)
        for tx_idx, entity_id in enumerate(df[column].values):
            entity_to_txs[entity_id].append(tx_idx)
        for tx_indices in entity_to_txs.values():
            if len(tx_indices) <= 1:
                continue
            tx_times = np.array([times_raw[k] for k in tx_indices], dtype=np.float64)
            # First index in tx_indices whose timestamp equals tx_times[pos]
            strict_left = np.searchsorted(tx_times, tx_times, side="left")
            for idx_pos, i in enumerate(tx_indices):
                end_past = int(strict_left[idx_pos])
                if end_past <= 0:
                    continue
                start_past = max(0, end_past - 10)
                for p in tx_indices[start_past:end_past]:
                    adj_list[i].append((p, rel_id))

    for i in range(num_nodes):
        seen: set[int] = set()
        deduped: list[tuple[int, int]] = []
        sorted_neighbors = sorted(adj_list[i], key=lambda item: times_raw[item[0]], reverse=True)
        for nbr, rel in sorted_neighbors:
            if nbr not in seen:
                seen.add(nbr)
                deduped.append((nbr, rel))
        adj_list[i] = deduped

    data_dict = {
        "X_cont": torch.tensor(scaled_cont, dtype=torch.float32),
        "X_cat": torch.tensor(x_cat_np, dtype=torch.long),
        "Y": torch.tensor(df["Labels"].values, dtype=torch.float32),
        "adj": adj_list,
        "times": torch.tensor(times_raw, dtype=torch.float32),
        "cat_dims": cat_dims,
        "cont_dim": scaled_cont.shape[1],
        "labeled_indices": labeled_indices,
        "train_end_time": train_end_time,
        "train_time_mask": torch.tensor(train_time_mask, dtype=torch.bool),
        "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
        "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
        "cat_vocabs": cat_vocabs,
    }
    torch.save(data_dict, cache_path)
    return data_dict
