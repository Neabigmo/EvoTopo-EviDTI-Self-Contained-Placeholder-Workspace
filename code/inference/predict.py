from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from code.common.io_utils import write_csv, write_json
from code.common.paths import DEFAULT_FEATURE_INDEX_CSV, artifact_dir
from code.common.task1_compat import normalize_strategy_identifier
from code.modeling.evotopo_evidti_surrogate import EvoTopoSurrogateConfig, EvoTopoSurrogateModel
from code.training.dataset import PlaceholderFeatureDataset


@torch.no_grad()
def predict_samples(
    *,
    task_name: str,
    checkpoint_path: str,
    feature_index_csv: str = str(DEFAULT_FEATURE_INDEX_CSV),
    strategy: str = "random",
    fold: int = 1,
    split_name: str = "test",
    batch_size: int = 16,
) -> dict[str, str | int]:
    canonical_strategy = normalize_strategy_identifier(strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PlaceholderFeatureDataset(
        feature_index_csv=feature_index_csv,
        strategy=canonical_strategy,
        fold=fold,
        split_name=split_name,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model = EvoTopoSurrogateModel(EvoTopoSurrogateConfig()).to(device)
    checkpoint = torch.load(Path(checkpoint_path).expanduser().resolve(), map_location=device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    rows = []
    for batch in loader:
        preds = model(
            batch["protein_tokens"].to(device),
            batch["drug_tokens"].to(device),
            batch["prior_vector"].to(device),
            batch["topology_tensor"].to(device),
            batch["relation_matrix"].to(device),
            batch["evidence_vector"].to(device),
        ).detach().cpu().tolist()
        for sample_id, pred in zip(batch["sample_id"], preds):
            rows.append({"sample_id": sample_id, "y_pred": pred})
    result_dir = artifact_dir("result", "inference", task_name)
    write_csv(result_dir / f"predictions_{split_name}.csv", rows)
    payload = {
        "checkpoint": checkpoint_path,
        "strategy": canonical_strategy,
        "fold": fold,
        "split": split_name,
        "prediction_count": len(rows),
    }
    write_json(result_dir / f"prediction_summary_{split_name}.json", payload)
    return payload
