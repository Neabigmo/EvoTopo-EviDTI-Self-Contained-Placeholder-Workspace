from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from code.common.io_utils import read_csv
from code.common.paths import DEFAULT_FEATURE_INDEX_CSV
from code.common.task1_compat import extract_delta_g, normalize_strategy_identifier


class PlaceholderFeatureDataset(Dataset):
    def __init__(
        self,
        *,
        feature_index_csv: str | Path = DEFAULT_FEATURE_INDEX_CSV,
        strategy: str = "random",
        fold: int = 1,
        split_name: str = "train",
    ) -> None:
        canonical_strategy = normalize_strategy_identifier(strategy)
        rows = read_csv(Path(feature_index_csv).expanduser().resolve())
        self.rows = [
            row
            for row in rows
            if normalize_strategy_identifier(row["strategy"]) == canonical_strategy
            and int(row["fold"]) == int(fold)
            and row["split"] == split_name
        ]
        if not self.rows:
            raise ValueError(f"No rows found for strategy={canonical_strategy} fold={fold} split={split_name}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        data = np.load(Path(row["feature_path"]))
        return {
            "sample_id": row["sample_id"],
            "protein_tokens": torch.as_tensor(data["protein_tokens"], dtype=torch.long),
            "drug_tokens": torch.as_tensor(data["drug_tokens"], dtype=torch.long),
            "prior_vector": torch.as_tensor(data["prior_vector"], dtype=torch.float32),
            "topology_tensor": torch.as_tensor(data["topology_tensor"], dtype=torch.float32),
            "relation_matrix": torch.as_tensor(data["relation_matrix"], dtype=torch.float32),
            "evidence_vector": torch.as_tensor(data["evidence_vector"], dtype=torch.float32),
            "target": torch.as_tensor(extract_delta_g(row)[0], dtype=torch.float32),
        }
