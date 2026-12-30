from __future__ import annotations

import numpy as np
import torch

from counterfraud.data.features import build_features, select_balanced_neighbors


class CausalGraphStore:
    """Compact GPU/RAM-resident strictly past-only 2-hop graph store for S-FFSD.

    Every stored directed edge (nbr -> node) strictly satisfies times[nbr] < times[node].
    Keeping the full 77,881-node graph tensors (~60 MB) in memory allows vectorized
    2-hop causal gathering and strict timestamp-gated GTAN risk-label masking with
    zero DataLoader serialization overhead.
    """

    def __init__(
        self,
        data_dict: dict,
        max_neighbors: int = 16,
        max_hop2_neighbors: int = 8,
        train_ratio: float = 0.55,
        val_ratio: float = 0.25,
        relation_quotas: tuple[int, int, int, int] = (6, 6, 2, 2),
    ):
        self.max_neighbors = max_neighbors
        self.max_hop2_neighbors = max_hop2_neighbors
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.relation_quotas = relation_quotas

        self.x_cont: torch.Tensor = data_dict["X_cont"].float()
        self.x_cat: torch.Tensor = data_dict["X_cat"].long()
        self.y_all: torch.Tensor = data_dict["Y"].long()
        self.times: torch.Tensor = data_dict["times"].float()
        self.cont_dim: int = int(data_dict["cont_dim"])
        self.cat_dims: list[int] = [int(c) for c in data_dict["cat_dims"]]
        self.num_nodes: int = int(self.x_cont.shape[0])
        self.num_relations: int = 4

        labeled_idx = np.asarray(data_dict["labeled_indices"], dtype=np.int64)
        num_labeled = len(labeled_idx)
        train_end = int(num_labeled * train_ratio)
        val_end = int(num_labeled * (train_ratio + val_ratio))

        self.train_idx = torch.tensor(labeled_idx[:train_end], dtype=torch.long)
        self.val_idx = torch.tensor(labeled_idx[train_end:val_end], dtype=torch.long)
        self.test_idx = torch.tensor(labeled_idx[val_end:], dtype=torch.long)

        self.train_end_time = float(self.times[self.train_idx[-1]].item())
        self.val_end_time = float(self.times[self.val_idx[-1]].item())

        train_y = self.y_all[self.train_idx].float()
        num_pos = float(train_y.sum().item())
        num_neg = float(len(train_y) - num_pos)
        self.pos_weight = num_neg / max(num_pos, 1.0)

        # Build padded strictly past-only neighbor tables [N, max_neighbors]
        adj_list: list[list[tuple[int, int]]] = data_dict["adj"]
        nbr_ids = torch.zeros((self.num_nodes, max_neighbors), dtype=torch.long)
        nbr_rels = torch.full((self.num_nodes, max_neighbors), self.num_relations, dtype=torch.long)
        nbr_dt = torch.zeros((self.num_nodes, max_neighbors), dtype=torch.float32)
        nbr_mask = torch.zeros((self.num_nodes, max_neighbors), dtype=torch.bool)
        rel_in_deg = torch.zeros((self.num_nodes, self.num_relations), dtype=torch.float32)

        times_np = self.times.numpy()
        for i, nbrs in enumerate(adj_list):
            if not nbrs:
                continue
            # Count past degrees per relation over full deduped past list
            for _, rel in nbrs:
                if 0 <= rel < self.num_relations:
                    rel_in_deg[i, rel] += 1.0
            clipped = select_balanced_neighbors(
                nbrs, max_neighbors=max_neighbors, quotas=relation_quotas
            )
            # Keep selected neighbors ordered by recency descending
            clipped.sort(key=lambda item: times_np[item[0]], reverse=True)
            m = len(clipped)
            nodes_i = [item[0] for item in clipped]
            rels_i = [item[1] for item in clipped]
            nbr_ids[i, :m] = torch.tensor(nodes_i, dtype=torch.long)
            nbr_rels[i, :m] = torch.tensor(rels_i, dtype=torch.long)
            nbr_dt[i, :m] = torch.tensor(
                np.maximum(0.0, times_np[i] - times_np[nodes_i]), dtype=torch.float32
            )
            nbr_mask[i, :m] = True

        self.nbr_ids = nbr_ids
        self.nbr_rels = nbr_rels
        self.nbr_dt = nbr_dt
        self.nbr_mask = nbr_mask
        self.rel_in_deg = rel_in_deg

        # Precompute strictly causal 2-hop recurrence/motif proxy per node:
        # [log1p(2-hop count), log1p(shared-neighbor triangle proxy)]
        total_deg = rel_in_deg.sum(dim=1)
        hop2_deg_sum = (total_deg[nbr_ids] * nbr_mask.float()).sum(dim=1)
        # Count how many 1-hop neighbors share an entity link with each other (past triangles)
        motif_counts = torch.zeros((self.num_nodes, 2), dtype=torch.float32)
        motif_counts[:, 0] = torch.log1p(hop2_deg_sum)
        # Approximate local triangle/recurrence density via max relation concentration + overlap
        max_rel_deg = rel_in_deg.max(dim=1).values
        motif_counts[:, 1] = torch.log1p(max_rel_deg * (total_deg > 1).float())
        self.motif_features = motif_counts

        # Keep preprocessing stats for streaming inference
        self.scaler_mean: torch.Tensor | None = data_dict.get("scaler_mean")
        self.scaler_scale: torch.Tensor | None = data_dict.get("scaler_scale")
        self.cat_vocabs: dict[str, dict[str, int]] = data_dict.get("cat_vocabs", {})

    @classmethod
    def from_csv(
        cls,
        csv_path: str = "S-FFSD.csv",
        cache_path: str | None = None,
        max_neighbors: int = 16,
        max_hop2_neighbors: int = 8,
        train_ratio: float = 0.55,
        val_ratio: float = 0.25,
    ) -> CausalGraphStore:
        data_dict = build_features(csv_path, cache_path=cache_path, train_ratio=train_ratio)
        return cls(
            data_dict=data_dict,
            max_neighbors=max_neighbors,
            max_hop2_neighbors=max_hop2_neighbors,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

    def to(self, device: torch.device | str) -> CausalGraphStore:
        self.x_cont = self.x_cont.to(device)
        self.x_cat = self.x_cat.to(device)
        self.y_all = self.y_all.to(device)
        self.times = self.times.to(device)
        self.nbr_ids = self.nbr_ids.to(device)
        self.nbr_rels = self.nbr_rels.to(device)
        self.nbr_dt = self.nbr_dt.to(device)
        self.nbr_mask = self.nbr_mask.to(device)
        self.rel_in_deg = self.rel_in_deg.to(device)
        self.motif_features = self.motif_features.to(device)
        return self

    def risk_states(
        self,
        node_ids: torch.Tensor,
        cutoff_time: float,
        mask_all: bool = False,
    ) -> torch.Tensor:
        """Compute leakage-safe GTAN risk state {0: benign, 1: fraud, 2: unlabeled/masked}.

        Any center node (mask_all=True), any unlabeled node (Y == 2), or any node with
        timestamp > cutoff_time receives state 2 (zero vector in nn.Embedding padding_idx=2).
        """
        if mask_all:
            return torch.full_like(node_ids, 2, dtype=torch.long)
        y_vals = self.y_all[node_ids]
        t_vals = self.times[node_ids]
        known_mask = ((y_vals == 0) | (y_vals == 1)) & (t_vals <= cutoff_time)
        return torch.where(known_mask, y_vals, torch.full_like(y_vals, 2))

    def gather_two_hop(self, target_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Gather strictly causal 1-hop [B, M1] and 2-hop [B, M1, M2] neighborhoods."""
        m2 = self.max_hop2_neighbors

        h1_ids = self.nbr_ids[target_ids]  # [B, M1]
        h1_rels = self.nbr_rels[target_ids]  # [B, M1]
        h1_dt = self.nbr_dt[target_ids]  # [B, M1]
        h1_mask = self.nbr_mask[target_ids]  # [B, M1]

        h2_ids = self.nbr_ids[h1_ids][:, :, :m2]  # [B, M1, M2]
        h2_rels = self.nbr_rels[h1_ids][:, :, :m2]  # [B, M1, M2]
        h2_dt = self.nbr_dt[h1_ids][:, :, :m2]  # [B, M1, M2]
        h2_mask = self.nbr_mask[h1_ids][:, :, :m2] & h1_mask.unsqueeze(-1)  # [B, M1, M2]

        return {
            "target_ids": target_ids,
            "h1_ids": h1_ids,
            "h1_rels": h1_rels,
            "h1_dt": h1_dt,
            "h1_mask": h1_mask,
            "h2_ids": h2_ids,
            "h2_rels": h2_rels,
            "h2_dt": h2_dt,
            "h2_mask": h2_mask,
        }
