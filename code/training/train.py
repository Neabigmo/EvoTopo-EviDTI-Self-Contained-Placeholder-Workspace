from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from code.common.io_utils import seed_everything, write_csv, write_json
from code.common.paths import DEFAULT_FEATURE_INDEX_CSV, PLACEHOLDER_BACKBONE_PATH, artifact_dir, ensure_workspace
from code.common.progress import SimpleProgress
from code.common.task1_compat import normalize_strategy_identifier
from code.modeling.evotopo_evidti_surrogate import EvoTopoSurrogateConfig, EvoTopoSurrogateModel
from code.training.dataset import PlaceholderFeatureDataset


@dataclass(frozen=True)
class TrainConfig:
    task_name: str
    strategy: str = "random"
    fold: int = 1
    feature_index_csv: str = str(DEFAULT_FEATURE_INDEX_CSV)
    backbone_path: str = str(PLACEHOLDER_BACKBONE_PATH)
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-3
    seed: int = 114514
    progress: bool = True


def _manual_sgd_step(model: EvoTopoSurrogateModel, learning_rate: float) -> None:
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is None:
                continue
            parameter -= learning_rate * parameter.grad
            parameter.grad.zero_()


@torch.no_grad()
def evaluate_loader(model: EvoTopoSurrogateModel, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    model.eval()
    predictions = []
    targets = []
    rows = []
    for batch in loader:
        preds = model(
            batch["protein_tokens"].to(device),
            batch["drug_tokens"].to(device),
            batch["prior_vector"].to(device),
            batch["topology_tensor"].to(device),
            batch["relation_matrix"].to(device),
            batch["evidence_vector"].to(device),
        )
        preds = preds.detach().cpu()
        truth = batch["target"].detach().cpu()
        predictions.extend(preds.tolist())
        targets.extend(truth.tolist())
        for sample_id, pred, target in zip(batch["sample_id"], preds.tolist(), truth.tolist()):
            rows.append({"sample_id": sample_id, "y_true": target, "y_pred": pred})
    pred_tensor = torch.tensor(predictions, dtype=torch.float32)
    truth_tensor = torch.tensor(targets, dtype=torch.float32)
    mae = torch.mean(torch.abs(pred_tensor - truth_tensor)).item()
    rmse = torch.sqrt(torch.mean((pred_tensor - truth_tensor) ** 2)).item()
    return {"mae": mae, "rmse": rmse}, rows


def train_model(config: TrainConfig) -> dict[str, str | float | int]:
    ensure_workspace()
    seed_everything(config.seed)
    strategy = normalize_strategy_identifier(config.strategy)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dataset = PlaceholderFeatureDataset(
        feature_index_csv=config.feature_index_csv,
        strategy=strategy,
        fold=config.fold,
        split_name="train",
    )
    val_dataset = PlaceholderFeatureDataset(
        feature_index_csv=config.feature_index_csv,
        strategy=strategy,
        fold=config.fold,
        split_name="val",
    )
    test_dataset = PlaceholderFeatureDataset(
        feature_index_csv=config.feature_index_csv,
        strategy=strategy,
        fold=config.fold,
        split_name="test",
    )
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

    model = EvoTopoSurrogateModel(EvoTopoSurrogateConfig()).to(device)
    backbone_path = Path(config.backbone_path).expanduser().resolve()
    if backbone_path.exists():
        checkpoint = torch.load(backbone_path, map_location=device)
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)

    criterion = nn.MSELoss()
    best_val = float("inf")
    history_rows = []
    checkpoint_dir = artifact_dir("checkpoints", "training", config.task_name)
    result_dir = artifact_dir("result", "training", config.task_name)
    bar = SimpleProgress(total=config.epochs, label="train-model", enabled=config.progress)

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            model.zero_grad(set_to_none=True)
            preds = model(
                batch["protein_tokens"].to(device),
                batch["drug_tokens"].to(device),
                batch["prior_vector"].to(device),
                batch["topology_tensor"].to(device),
                batch["relation_matrix"].to(device),
                batch["evidence_vector"].to(device),
            )
            loss = criterion(preds, batch["target"].to(device))
            loss.backward()
            _manual_sgd_step(model, config.learning_rate)
            running_loss += float(loss.item())
            batch_count += 1
        val_metrics, _ = evaluate_loader(model, val_loader, device)
        train_loss = running_loss / max(1, batch_count)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
            }
        )
        if val_metrics["rmse"] < best_val:
            best_val = val_metrics["rmse"]
            torch.save({"config": EvoTopoSurrogateConfig().__dict__, "state_dict": model.state_dict()}, checkpoint_dir / "best.pt")
        bar.update(detail=f"epoch={epoch} train_loss={train_loss:.4f} val_rmse={val_metrics['rmse']:.4f}")
    bar.close(detail="training-finished")
    torch.save({"config": EvoTopoSurrogateConfig().__dict__, "state_dict": model.state_dict()}, checkpoint_dir / "latest.pt")

    best_checkpoint = torch.load(checkpoint_dir / "best.pt", map_location=device)
    model.load_state_dict(best_checkpoint["state_dict"], strict=True)
    val_metrics, val_rows = evaluate_loader(model, val_loader, device)
    test_metrics, test_rows = evaluate_loader(model, test_loader, device)

    write_csv(result_dir / "history.csv", history_rows)
    write_csv(result_dir / "predictions_val.csv", val_rows)
    write_csv(result_dir / "predictions_test.csv", test_rows)
    metrics = {
        "strategy": strategy,
        "fold": config.fold,
        "epochs": config.epochs,
        "best_val_rmse": best_val,
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "checkpoint": str(checkpoint_dir / "best.pt"),
    }
    write_json(result_dir / "metrics.json", metrics)
    return metrics
