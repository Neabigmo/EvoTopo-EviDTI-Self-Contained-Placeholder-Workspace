from __future__ import annotations

from dataclasses import dataclass

from code.common.io_utils import write_json
from code.common.paths import PLACEHOLDER_BACKBONE_PATH, artifact_dir
from code.common.task1_compat import normalize_strategy_identifier
from code.data_processing.placeholder_data import build_features, bootstrap_placeholders, prepare_splits
from code.evaluation.evaluate import evaluate_model
from code.inference.predict import predict_samples
from code.training.train import TrainConfig, train_model


@dataclass(frozen=True)
class DemoPipelineConfig:
    task_name: str
    strategy: str = "random"
    fold: int = 1
    epochs: int = 3
    batch_size: int = 16
    drug_count: int = 15
    protein_count: int = 15
    overwrite: bool = False
    progress: bool = True


def run_demo_pipeline(config: DemoPipelineConfig) -> dict[str, object]:
    strategy = normalize_strategy_identifier(config.strategy)
    bootstrap_result = bootstrap_placeholders(
        task_name=f"{config.task_name}_bootstrap",
        drug_count=config.drug_count,
        protein_count=config.protein_count,
        overwrite=config.overwrite,
        progress=config.progress,
    )
    split_result = prepare_splits(
        task_name=f"{config.task_name}_splits",
        fold=config.fold,
        overwrite=config.overwrite,
        progress=config.progress,
    )
    feature_result = build_features(
        task_name=f"{config.task_name}_features",
        fold=config.fold,
        overwrite=config.overwrite,
        progress=config.progress,
    )
    train_result = train_model(
        TrainConfig(
            task_name=f"{config.task_name}_train",
            strategy=strategy,
            fold=config.fold,
            epochs=config.epochs,
            batch_size=config.batch_size,
            backbone_path=str(PLACEHOLDER_BACKBONE_PATH),
            progress=config.progress,
        )
    )
    evaluation_result = evaluate_model(
        task_name=f"{config.task_name}_eval",
        checkpoint_path=str(train_result["checkpoint"]),
        strategy=strategy,
        fold=config.fold,
        split_name="test",
        batch_size=config.batch_size,
    )
    inference_result = predict_samples(
        task_name=f"{config.task_name}_infer",
        checkpoint_path=str(train_result["checkpoint"]),
        strategy=strategy,
        fold=config.fold,
        split_name="test",
        batch_size=config.batch_size,
    )
    summary = {
        "task_name": config.task_name,
        "strategy": strategy,
        "fold": config.fold,
        "bootstrap": bootstrap_result,
        "splits": split_result,
        "features": feature_result,
        "train": train_result,
        "evaluation": evaluation_result,
        "inference": inference_result,
    }
    result_dir = artifact_dir("result", "reporting", config.task_name)
    mapping_dir = artifact_dir("mapping", "reporting", config.task_name)
    write_json(result_dir / "pipeline_summary.json", summary)
    write_json(mapping_dir / "artifact_manifest.json", summary)
    return summary


def workspace_summary(task_name: str) -> dict[str, object]:
    summary = {
        "pipeline_summary": str(artifact_dir("result", "reporting", task_name) / "pipeline_summary.json"),
        "artifact_manifest": str(artifact_dir("mapping", "reporting", task_name) / "artifact_manifest.json"),
    }
    return summary
