from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from code.common.io_utils import write_csv, write_json
from code.common.paths import DEFAULT_FEATURE_INDEX_CSV, artifact_dir
from code.common.task1_compat import normalize_strategy_identifier
from code.modeling.evotopo_evidti_surrogate import EvoTopoSurrogateConfig, EvoTopoSurrogateModel
from code.training.dataset import PlaceholderFeatureDataset
from code.training.train import evaluate_loader


def evaluate_model(
    *,
    task_name: str,
    checkpoint_path: str,
    feature_index_csv: str = str(DEFAULT_FEATURE_INDEX_CSV),
    strategy: str = "random",
    fold: int = 1,
    split_name: str = "test",
    batch_size: int = 16,
) -> dict[str, str | float]:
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
    metrics, rows = evaluate_loader(model, loader, device)
    result_dir = artifact_dir("result", "evaluation", task_name)
    write_csv(result_dir / f"predictions_{split_name}.csv", rows)
    payload = {"strategy": canonical_strategy, "fold": fold, "split": split_name, **metrics, "checkpoint": checkpoint_path}
    write_json(result_dir / f"metrics_{split_name}.json", payload)
    return payload
