from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import hashlib
from pathlib import Path
import math
import random
import shutil

import numpy as np
import torch

from code.common.io_utils import (
    AMINO_ALPHABET,
    SMILES_ALPHABET,
    ensure_ascii_token_ids,
    read_csv,
    seed_everything,
    stable_int_from_text,
    write_csv,
    write_json,
)
from code.common.paths import (
    DEFAULT_DRUG_CSV,
    DEFAULT_FEATURE_INDEX_CSV,
    DEFAULT_MANIFEST_JSON,
    DEFAULT_PROTEIN_CSV,
    DEFAULT_SAMPLE_CSV,
    PLACEHOLDER_BACKBONE_PATH,
    PLACEHOLDER_CATALOG_DIR,
    PLACEHOLDER_FEATURE_DIR,
    PLACEHOLDER_SPLIT_DIR,
    artifact_dir,
    canonicalize_path,
    ensure_workspace,
)
from code.common.progress import SimpleProgress
from code.common.task1_compat import CANONICAL_STRATEGIES, extract_delta_g
from code.modeling.evotopo_evidti_surrogate import EvoTopoSurrogateConfig, EvoTopoSurrogateModel


STRATEGIES = CANONICAL_STRATEGIES
FOLD_SEEDS = {1: 114514, 2: 42, 3: 215, 4: 3407, 5: 256}
SPLIT_ORDER = ("train", "val", "test")


@dataclass(frozen=True)
class PlaceholderPaths:
    drugs_csv: Path = DEFAULT_DRUG_CSV
    proteins_csv: Path = DEFAULT_PROTEIN_CSV
    samples_csv: Path = DEFAULT_SAMPLE_CSV
    manifest_json: Path = DEFAULT_MANIFEST_JSON
    split_root: Path = PLACEHOLDER_SPLIT_DIR
    feature_index_csv: Path = DEFAULT_FEATURE_INDEX_CSV
    backbone_path: Path = PLACEHOLDER_BACKBONE_PATH


def _make_sequence(index: int, length: int = 48) -> str:
    return "".join(AMINO_ALPHABET[(index + offset * 3) % len(AMINO_ALPHABET)] for offset in range(length))


def _make_smiles(index: int) -> str:
    patterns = ["CCO", "CCN", "C1=CC=CC=C1", "CC(=O)O", "CN(C)C", "CNC(=O)O"]
    return patterns[index % len(patterns)] + "C" * (index % 4)


def _placeholder_target(drug_idx: int, protein_idx: int) -> float:
    return 5.5 + 0.08 * drug_idx + 0.05 * protein_idx + 0.02 * math.sin((drug_idx + 1) * (protein_idx + 1))


def bootstrap_placeholders(
    *,
    task_name: str,
    drug_count: int = 15,
    protein_count: int = 15,
    overwrite: bool = False,
    seed: int = 114514,
    progress: bool = True,
) -> dict[str, str | int]:
    ensure_workspace()
    paths = PlaceholderPaths()
    if paths.samples_csv.exists() and not overwrite:
        return {
            "status": "reused",
            "samples_csv": canonicalize_path(paths.samples_csv),
            "backbone_path": canonicalize_path(paths.backbone_path),
            "manifest_json": canonicalize_path(paths.manifest_json),
        }

    seed_everything(seed)
    PLACEHOLDER_CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    paths.backbone_path.parent.mkdir(parents=True, exist_ok=True)

    proteins = []
    for protein_idx in range(protein_count):
        proteins.append(
            {
                "protein_id": f"p{protein_idx + 1:03d}",
                "sequence": _make_sequence(protein_idx),
                "protein_family": f"family_{protein_idx % 4}",
            }
        )
    drugs = []
    for drug_idx in range(drug_count):
        drugs.append(
            {
                "drug_id": f"d{drug_idx + 1:03d}",
                "smiles": _make_smiles(drug_idx),
                "scaffold_group": f"scaffold_{drug_idx % 5}",
            }
        )

    samples = []
    bar = SimpleProgress(total=drug_count * protein_count, label="bootstrap-placeholders", enabled=progress)
    for drug_idx, drug in enumerate(drugs):
        for protein_idx, protein in enumerate(proteins):
            sample_id = f"s_{drug['drug_id']}_{protein['protein_id']}"
            samples.append(
                {
                    "sample_id": sample_id,
                    "drug_id": drug["drug_id"],
                    "protein_id": protein["protein_id"],
                    "delta_g": f"{_placeholder_target(drug_idx, protein_idx):.6f}",
                }
            )
            bar.update(detail=sample_id)
    bar.close(detail="catalog-ready")

    write_csv(paths.drugs_csv, drugs, ["drug_id", "smiles", "scaffold_group"])
    write_csv(paths.proteins_csv, proteins, ["protein_id", "sequence", "protein_family"])
    write_csv(paths.samples_csv, samples, ["sample_id", "drug_id", "protein_id", "delta_g"])

    model = EvoTopoSurrogateModel(EvoTopoSurrogateConfig())
    torch.save({"config": EvoTopoSurrogateConfig().__dict__, "state_dict": model.state_dict()}, paths.backbone_path)

    summary = {
        "workspace_root": canonicalize_path(PLACEHOLDER_CATALOG_DIR.parents[2]),
        "output_root": canonicalize_path(PLACEHOLDER_CATALOG_DIR.parents[2]),
        "drug_count": drug_count,
        "protein_count": protein_count,
        "sample_count": len(samples),
        "target_field": "delta_g",
        "target_field_aliases": ["delta_g", "y", "target", "dg", "\u0394g"],
        "samples_csv": canonicalize_path(paths.samples_csv),
        "drugs_csv": canonicalize_path(paths.drugs_csv),
        "proteins_csv": canonicalize_path(paths.proteins_csv),
        "backbone_path": canonicalize_path(paths.backbone_path),
        "strategies": list(STRATEGIES),
    }
    write_json(paths.manifest_json, summary)
    write_json(artifact_dir("result", "data_processing", task_name) / "bootstrap_summary.json", summary)
    write_csv(
        artifact_dir("mapping", "data_processing", task_name) / "catalog_summary.csv",
        [
            {"item": "drug_count", "value": drug_count},
            {"item": "protein_count", "value": protein_count},
            {"item": "sample_count", "value": len(samples)},
        ],
        ["item", "value"],
    )
    return summary


def _split_counts(
    total: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0
    if any(r <= 0 for r in split_ratios):
        raise ValueError(f"split_ratios must all be > 0, got {split_ratios}")
    ratio_sum = sum(split_ratios)
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")
    train = int(total * split_ratios[0])
    val = int(total * split_ratios[1])
    test = total - train - val
    if total >= 3:
        train = max(1, train)
        val = max(1, val)
        test = max(1, total - train - val)
    if train + val + test > total:
        overflow = train + val + test - total
        train = max(0, train - overflow)
    test = max(0, total - train - val)
    return train, val, test


def _partition(
    values: list[str],
    seed: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, set[str]]:
    shuffled = list(values)
    random.Random(seed).shuffle(shuffled)
    train_n, val_n, _ = _split_counts(len(shuffled), split_ratios=split_ratios)
    train_values = set(shuffled[:train_n])
    val_values = set(shuffled[train_n:train_n + val_n])
    test_values = set(shuffled[train_n + val_n:])
    return {"train": train_values, "val": val_values, "test": test_values}


def _expected_count_map(total: int, split_ratios: tuple[float, float, float]) -> dict[str, int]:
    train_n, val_n, test_n = _split_counts(total, split_ratios=split_ratios)
    return {"train": train_n, "val": val_n, "test": test_n}


def _assign_by_ordered_rows(
    ordered_rows: list[dict[str, str]],
    split_ratios: tuple[float, float, float],
) -> dict[str, list[dict[str, str]]]:
    counts = _expected_count_map(len(ordered_rows), split_ratios=split_ratios)
    train_n = counts["train"]
    val_n = counts["val"]
    return {
        "train": [dict(row, split="train") for row in ordered_rows[:train_n]],
        "val": [dict(row, split="val") for row in ordered_rows[train_n:train_n + val_n]],
        "test": [dict(row, split="test") for row in ordered_rows[train_n + val_n:]],
    }


def _assign_by_rank(
    rows: list[dict[str, str]],
    ranker,
    split_ratios: tuple[float, float, float],
) -> dict[str, list[dict[str, str]]]:
    ordered_rows = sorted(rows, key=ranker)
    return _assign_by_ordered_rows(ordered_rows, split_ratios=split_ratios)


def _assign_random(
    rows: list[dict[str, str]],
    seed: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return _assign_by_ordered_rows(shuffled, split_ratios=split_ratios)


def _assign_by_key(
    rows: list[dict[str, str]],
    key: str,
    seed: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[dict[str, str]]]:
    salt = stable_int_from_text(f"{key}:{seed}")
    return _assign_by_rank(
        rows,
        ranker=lambda row: (
            stable_int_from_text(f"group:{row[key]}:{salt}"),
            stable_int_from_text(f"sample:{row['sample_id']}:{salt}"),
        ),
        split_ratios=split_ratios,
    )


def _assign_both(
    rows: list[dict[str, str]],
    seed: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[dict[str, str]]]:
    salt = stable_int_from_text(f"both:{seed}")
    return _assign_by_rank(
        rows,
        ranker=lambda row: (
            stable_int_from_text(f"drug:{row['drug_id']}:{salt}"),
            stable_int_from_text(f"protein:{row['protein_id']}:{salt}"),
            stable_int_from_text(f"pair:{row['sample_id']}:{salt}"),
        ),
        split_ratios=split_ratios,
    )


def _strategy_assignments(
    rows: list[dict[str, str]],
    seed: int,
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, dict[str, list[dict[str, str]]]]:
    return {
        "random": _assign_random(rows, seed, split_ratios=split_ratios),
        "protein_cluster": _assign_by_key(rows, "protein_id", seed + 1, split_ratios=split_ratios),
        "ligand_scaffold": _assign_by_key(rows, "drug_id", seed + 2, split_ratios=split_ratios),
        "coldboth": _assign_both(rows, seed + 3, split_ratios=split_ratios),
    }


def _normalize_sample_rows(
    rows: list[dict[str, str]],
    *,
    delta_g_only: bool = True,
) -> list[dict[str, str]]:
    normalized = []
    for index, row in enumerate(rows, start=1):
        try:
            delta_g, field = extract_delta_g(row)
        except KeyError:
            if delta_g_only:
                continue
            raise
        normalized_row = dict(row)
        normalized_row["delta_g"] = f"{delta_g:.6f}"
        normalized_row["y"] = f"{delta_g:.6f}"
        normalized_row["target_source_field"] = field
        normalized_row["original_row_index"] = str(index)
        normalized.append(normalized_row)
    return normalized


def _select_sample_rows(rows: list[dict[str, str]], sample_limit: int, seed: int) -> list[dict[str, str]]:
    if sample_limit <= 0 or len(rows) <= sample_limit:
        selected = list(rows)
    else:
        shuffled = list(rows)
        random.Random(seed).shuffle(shuffled)
        selected = shuffled[:sample_limit]
    selected_sorted = sorted(selected, key=lambda item: int(item["original_row_index"]))
    output = []
    for idx, row in enumerate(selected_sorted, start=1):
        output.append({**row, "selected_index": str(idx)})
    return output


def _build_ratio_validation_rows(
    strategy: str,
    split_map: dict[str, list[dict[str, str]]],
    split_ratios: tuple[float, float, float],
) -> list[dict[str, str]]:
    total = sum(len(split_map[name]) for name in SPLIT_ORDER)
    ratio_lookup = dict(zip(SPLIT_ORDER, split_ratios))
    expected_count_lookup = _expected_count_map(total, split_ratios)
    rows: list[dict[str, str]] = []
    for split_name in SPLIT_ORDER:
        count = len(split_map[split_name])
        actual_ratio = (count / total) if total > 0 else 0.0
        expected_ratio = ratio_lookup[split_name]
        expected_count = expected_count_lookup[split_name]
        rows.append(
            {
                "strategy": strategy,
                "split": split_name,
                "count": str(count),
                "total": str(total),
                "expected_count": str(expected_count),
                "expected_ratio": f"{expected_ratio:.6f}",
                "actual_ratio": f"{actual_ratio:.6f}",
                "ratio_abs_diff": f"{abs(actual_ratio - expected_ratio):.6f}",
                "count_match": "1" if count == expected_count else "0",
            }
        )
    return rows


def _build_mode_difference_rows(
    assignments: dict[str, dict[str, list[dict[str, str]]]],
) -> list[dict[str, str]]:
    split_by_strategy: dict[str, dict[str, str]] = {}
    for strategy, split_map in assignments.items():
        mapping: dict[str, str] = {}
        for split_name in SPLIT_ORDER:
            for row in split_map[split_name]:
                mapping[row["sample_id"]] = split_name
        split_by_strategy[strategy] = mapping

    strategies = sorted(split_by_strategy.keys())
    rows: list[dict[str, str]] = []
    for left, right in combinations(strategies, 2):
        left_map = split_by_strategy[left]
        right_map = split_by_strategy[right]
        sample_ids = sorted(set(left_map.keys()) & set(right_map.keys()))
        same_count = sum(1 for sid in sample_ids if left_map[sid] == right_map[sid])
        diff_count = len(sample_ids) - same_count
        train_left = {sid for sid in sample_ids if left_map[sid] == "train"}
        train_right = {sid for sid in sample_ids if right_map[sid] == "train"}
        val_left = {sid for sid in sample_ids if left_map[sid] == "val"}
        val_right = {sid for sid in sample_ids if right_map[sid] == "val"}
        test_left = {sid for sid in sample_ids if left_map[sid] == "test"}
        test_right = {sid for sid in sample_ids if right_map[sid] == "test"}

        def _jaccard(a: set[str], b: set[str]) -> float:
            union = len(a | b)
            if union == 0:
                return 1.0
            return len(a & b) / union

        rows.append(
            {
                "strategy_left": left,
                "strategy_right": right,
                "shared_sample_count": str(len(sample_ids)),
                "same_split_count": str(same_count),
                "different_split_count": str(diff_count),
                "agreement_rate": f"{(same_count / len(sample_ids)) if sample_ids else 0.0:.6f}",
                "train_jaccard": f"{_jaccard(train_left, train_right):.6f}",
                "val_jaccard": f"{_jaccard(val_left, val_right):.6f}",
                "test_jaccard": f"{_jaccard(test_left, test_right):.6f}",
            }
        )
    return rows


def _split_lookup_by_strategy(
    assignments: dict[str, dict[str, list[dict[str, str]]]],
) -> dict[str, dict[str, str]]:
    split_by_strategy: dict[str, dict[str, str]] = {}
    for strategy, split_map in assignments.items():
        mapping: dict[str, str] = {}
        for split_name in SPLIT_ORDER:
            for row in split_map[split_name]:
                mapping[row["sample_id"]] = split_name
        split_by_strategy[strategy] = mapping
    return split_by_strategy


def _validate_strategy_counts_and_uniqueness(
    assignments: dict[str, dict[str, list[dict[str, str]]]],
    all_rows: list[dict[str, str]],
    split_ratios: tuple[float, float, float],
    *,
    strict_task2: bool,
) -> None:
    all_ids = {row["sample_id"] for row in all_rows}
    expected_counts = _expected_count_map(len(all_rows), split_ratios=split_ratios)
    signatures: dict[str, tuple[tuple[str, str], ...]] = {}
    for strategy, split_map in assignments.items():
        seen: dict[str, str] = {}
        for split_name in SPLIT_ORDER:
            for row in split_map[split_name]:
                sample_id = row["sample_id"]
                if sample_id in seen:
                    raise ValueError(f"duplicate sample_id in strategy={strategy}: {sample_id}")
                seen[sample_id] = split_name
        seen_ids = set(seen.keys())
        if seen_ids != all_ids:
            missing = len(all_ids - seen_ids)
            extra = len(seen_ids - all_ids)
            raise ValueError(
                f"strategy={strategy} split coverage mismatch: missing={missing}, extra={extra}, "
                f"expected_total={len(all_ids)}, actual_total={len(seen_ids)}"
            )
        if strict_task2:
            for split_name in SPLIT_ORDER:
                actual_count = len(split_map[split_name])
                expected_count = expected_counts[split_name]
                if actual_count != expected_count:
                    raise ValueError(
                        f"Task2 strict ratio violated in strategy={strategy}, split={split_name}: "
                        f"expected_count={expected_count}, actual_count={actual_count}"
                    )
        signatures[strategy] = tuple(sorted(seen.items()))
    if strict_task2:
        signature_to_strategies: dict[tuple[tuple[str, str], ...], list[str]] = {}
        for strategy, signature in signatures.items():
            signature_to_strategies.setdefault(signature, []).append(strategy)
        duplicated = [names for names in signature_to_strategies.values() if len(names) > 1]
        if duplicated:
            groups = "; ".join(",".join(sorted(names)) for names in duplicated)
            raise ValueError(f"Task2 mode uniqueness violated: duplicated split signatures detected: {groups}")


def prepare_splits(
    *,
    task_name: str,
    fold: int = 1,
    delta_g_only: bool = False,
    sample_limit: int = 0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    task2_mode: bool = False,
    overwrite: bool = False,
    progress: bool = True,
) -> dict[str, object]:
    ensure_workspace()
    paths = PlaceholderPaths()
    if fold not in FOLD_SEEDS:
        raise ValueError(f"Unsupported fold: {fold}")
    if task2_mode:
        delta_g_only = True
        sample_limit = sample_limit if sample_limit > 0 else 100
        train_ratio, val_ratio, test_ratio = 0.8, 0.1, 0.1
    split_ratios = (float(train_ratio), float(val_ratio), float(test_ratio))
    rows = _normalize_sample_rows(read_csv(paths.samples_csv), delta_g_only=delta_g_only)
    selected_rows = _select_sample_rows(rows, sample_limit=int(sample_limit), seed=FOLD_SEEDS[fold])
    split_root = paths.split_root
    if overwrite and split_root.exists():
        for child in split_root.glob("**/*"):
            if child.is_file():
                child.unlink()
    assignments = _strategy_assignments(selected_rows, FOLD_SEEDS[fold], split_ratios=split_ratios)
    _validate_strategy_counts_and_uniqueness(
        assignments,
        selected_rows,
        split_ratios,
        strict_task2=task2_mode,
    )
    summary_rows = []
    ratio_rows: list[dict[str, str]] = []
    bar = SimpleProgress(total=len(STRATEGIES), label="prepare-splits", enabled=progress)
    for strategy, split_map in assignments.items():
        fold_dir = split_root / strategy / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_rows in split_map.items():
            write_csv(
                fold_dir / f"{split_name}.csv",
                split_rows,
                [
                    "sample_id",
                    "drug_id",
                    "protein_id",
                    "delta_g",
                    "y",
                    "split",
                    "target_source_field",
                    "original_row_index",
                    "selected_index",
                ],
            )
        meta = {
            "strategy": strategy,
            "fold": fold,
            "counts": {key: len(value) for key, value in split_map.items()},
            "source": "internal_placeholder_catalog",
            "target_field": "delta_g",
            "split_ratios": {
                "train": split_ratios[0],
                "val": split_ratios[1],
                "test": split_ratios[2],
            },
            "delta_g_only": delta_g_only,
            "sample_limit": sample_limit,
        }
        write_json(fold_dir / "meta.json", meta)
        summary_rows.append({
            "strategy": strategy,
            "fold": fold,
            "train_count": len(split_map["train"]),
            "val_count": len(split_map["val"]),
            "test_count": len(split_map["test"]),
        })
        ratio_rows.extend(_build_ratio_validation_rows(strategy, split_map, split_ratios))
        bar.update(detail=strategy)
    bar.close(detail="splits-ready")
    split_lookup = _split_lookup_by_strategy(assignments)
    mapping_dir = artifact_dir("mapping", "data_processing", task_name)
    result_dir = artifact_dir("result", "data_processing", task_name)
    report_dir = artifact_dir("report", "data_processing", task_name)
    original_index_mapping_csv = mapping_dir / "original_index_mapping.csv"
    write_csv(
        original_index_mapping_csv,
        [
            {
                "selected_index": row["selected_index"],
                "sample_id": row["sample_id"],
                "drug_id": row["drug_id"],
                "protein_id": row["protein_id"],
                "delta_g": row["delta_g"],
                "target_source_field": row["target_source_field"],
                "original_row_index": row["original_row_index"],
                "split_random": split_lookup.get("random", {}).get(row["sample_id"], ""),
                "split_protein_cluster": split_lookup.get("protein_cluster", {}).get(row["sample_id"], ""),
                "split_ligand_scaffold": split_lookup.get("ligand_scaffold", {}).get(row["sample_id"], ""),
                "split_coldboth": split_lookup.get("coldboth", {}).get(row["sample_id"], ""),
            }
            for row in selected_rows
        ],
        [
            "selected_index",
            "sample_id",
            "drug_id",
            "protein_id",
            "delta_g",
            "target_source_field",
            "original_row_index",
            "split_random",
            "split_protein_cluster",
            "split_ligand_scaffold",
            "split_coldboth",
        ],
    )
    ratio_validation_csv = result_dir / "split_ratio_validation.csv"
    write_csv(
        ratio_validation_csv,
        ratio_rows,
        [
            "strategy",
            "split",
            "count",
            "total",
            "expected_count",
            "expected_ratio",
            "actual_ratio",
            "ratio_abs_diff",
            "count_match",
        ],
    )
    mode_difference_rows = _build_mode_difference_rows(assignments)
    mode_difference_csv = report_dir / "mode_difference_report.csv"
    write_csv(
        mode_difference_csv,
        mode_difference_rows,
        [
            "strategy_left",
            "strategy_right",
            "shared_sample_count",
            "same_split_count",
            "different_split_count",
            "agreement_rate",
            "train_jaccard",
            "val_jaccard",
            "test_jaccard",
        ],
    )
    mode_report_md = report_dir / "mode_difference_report.md"
    lines = [
        "# 四模式差异性报告",
        "",
        f"- fold: {fold}",
        f"- delta_g_only: {delta_g_only}",
        f"- sample_limit: {sample_limit}",
        f"- split_ratios: train={split_ratios[0]:.2f}, val={split_ratios[1]:.2f}, test={split_ratios[2]:.2f}",
        "",
        "| left | right | shared | same | diff | agreement | train_jaccard | val_jaccard | test_jaccard |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in mode_difference_rows:
        lines.append(
            "| "
            f"{row['strategy_left']} | {row['strategy_right']} | {row['shared_sample_count']} | "
            f"{row['same_split_count']} | {row['different_split_count']} | {row['agreement_rate']} | "
            f"{row['train_jaccard']} | {row['val_jaccard']} | {row['test_jaccard']} |"
        )
    mode_report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(artifact_dir("mapping", "data_processing", task_name) / "split_summary.csv", summary_rows)
    summary = {
        "split_root": canonicalize_path(split_root),
        "fold": fold,
        "sample_count": len(selected_rows),
        "delta_g_only": delta_g_only,
        "split_ratios": {"train": split_ratios[0], "val": split_ratios[1], "test": split_ratios[2]},
        "original_index_mapping_csv": canonicalize_path(original_index_mapping_csv),
        "ratio_validation_csv": canonicalize_path(ratio_validation_csv),
        "mode_difference_report_csv": canonicalize_path(mode_difference_csv),
        "mode_difference_report_md": canonicalize_path(mode_report_md),
        "strategies": summary_rows,
    }
    write_json(artifact_dir("result", "data_processing", task_name) / "split_summary.json", summary)
    return summary


def _sample_lookup() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]], list[dict[str, str]]]:
    drugs = {row["drug_id"]: row for row in read_csv(DEFAULT_DRUG_CSV)}
    proteins = {row["protein_id"]: row for row in read_csv(DEFAULT_PROTEIN_CSV)}
    samples = _normalize_sample_rows(read_csv(DEFAULT_SAMPLE_CSV))
    return drugs, proteins, samples


def _feature_payload(sample_row: dict[str, str], drug_row: dict[str, str], protein_row: dict[str, str]) -> dict[str, np.ndarray]:
    seed = stable_int_from_text(sample_row["sample_id"])
    rng = np.random.default_rng(seed)
    drug_idx = int(drug_row["drug_id"][1:])
    protein_idx = int(protein_row["protein_id"][1:])
    protein_tokens = ensure_ascii_token_ids(protein_row["sequence"], AMINO_ALPHABET, 24)
    drug_tokens = ensure_ascii_token_ids(drug_row["smiles"], SMILES_ALPHABET, 16)
    prior_vector = np.asarray([
        drug_idx / 20.0,
        protein_idx / 20.0,
        len(drug_row["smiles"]) / 20.0,
        len(protein_row["sequence"]) / 60.0,
        math.sin(drug_idx),
        math.cos(protein_idx),
        (drug_idx * protein_idx) / 400.0,
        (drug_idx + protein_idx) / 40.0,
        drug_idx % 5,
        protein_idx % 4,
        drug_idx % 3,
        protein_idx % 3,
    ], dtype=np.float32)
    topology_tensor = rng.normal(loc=0.0, scale=1.0, size=(3, 6, 4)).astype(np.float32)
    relation_matrix = rng.uniform(low=-1.0, high=1.0, size=(6, 6)).astype(np.float32)
    relation_matrix = (relation_matrix + relation_matrix.T) / 2.0
    target_value, _ = extract_delta_g(sample_row)
    evidence_vector = rng.normal(loc=target_value, scale=0.25, size=(10,)).astype(np.float32)
    return {
        "protein_tokens": protein_tokens,
        "drug_tokens": drug_tokens,
        "prior_vector": prior_vector,
        "topology_tensor": topology_tensor,
        "relation_matrix": relation_matrix,
        "evidence_vector": evidence_vector,
        "target": np.asarray([target_value], dtype=np.float32),
    }


def build_features(*, task_name: str, fold: int = 1, overwrite: bool = False, progress: bool = True) -> dict[str, str | int]:
    ensure_workspace()
    paths = PlaceholderPaths()
    drugs, proteins, samples = _sample_lookup()
    sample_rows = {row["sample_id"]: row for row in samples}
    feature_sample_dir = PLACEHOLDER_FEATURE_DIR / "samples"
    feature_index_dir = PLACEHOLDER_FEATURE_DIR / "index"
    feature_sample_dir.mkdir(parents=True, exist_ok=True)
    feature_index_rows = []
    bar = SimpleProgress(total=len(samples), label="build-features", enabled=progress)
    for sample in samples:
        sample_id = sample["sample_id"]
        feature_path = feature_sample_dir / f"{sample_id}.npz"
        if overwrite or not feature_path.exists():
            payload = _feature_payload(sample, drugs[sample["drug_id"]], proteins[sample["protein_id"]])
            np.savez(feature_path, **payload)
        bar.update(detail=sample_id)
    bar.close(detail="feature-files-ready")
    for strategy in STRATEGIES:
        fold_dir = paths.split_root / strategy / f"fold{fold}"
        for split_name in ("train", "val", "test"):
            for row in read_csv(fold_dir / f"{split_name}.csv"):
                sample_id = row["sample_id"]
                sample_row = sample_rows[sample_id]
                feature_index_rows.append(
                    {
                        "sample_id": sample_id,
                        "drug_id": row["drug_id"],
                        "protein_id": row["protein_id"],
                        "strategy": strategy,
                        "fold": fold,
                        "split": split_name,
                        "delta_g": sample_row["delta_g"],
                        "y": sample_row["y"],
                        "feature_path": canonicalize_path(feature_sample_dir / f"{sample_id}.npz"),
                        "backbone_path": canonicalize_path(paths.backbone_path),
                    }
                )
    write_csv(paths.feature_index_csv, feature_index_rows)
    schema_rows = [
        {"field": "protein_tokens", "shape": "24", "description": "Placeholder protein token ids"},
        {"field": "drug_tokens", "shape": "16", "description": "Placeholder drug token ids"},
        {"field": "prior_vector", "shape": "12", "description": "Placeholder prior statistics"},
        {"field": "topology_tensor", "shape": "3x6x4", "description": "Placeholder topology branch tensor"},
        {"field": "relation_matrix", "shape": "6x6", "description": "Placeholder relation matrix"},
        {"field": "evidence_vector", "shape": "10", "description": "Placeholder evidence vector"},
    ]
    write_csv(artifact_dir("mapping", "data_processing", task_name) / "feature_schema.csv", schema_rows)
    summary = {
        "feature_index_csv": canonicalize_path(paths.feature_index_csv),
        "feature_file_count": len(samples),
        "feature_index_row_count": len(feature_index_rows),
        "target_field": "delta_g",
    }
    write_json(artifact_dir("result", "data_processing", task_name) / "feature_summary.json", summary)
    return summary


def _sha256_of_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _copy_with_checksum(
    *,
    source: Path,
    destination: Path,
    sample_id: str,
    asset_kind: str,
    overwrite: bool,
) -> dict[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and overwrite:
        destination.unlink()
    if not destination.exists():
        shutil.copy2(source, destination)
    source_sha256 = _sha256_of_file(source)
    destination_sha256 = _sha256_of_file(destination)
    status = "ok" if source_sha256 == destination_sha256 else "checksum_mismatch"
    return {
        "sample_id": sample_id,
        "asset_kind": asset_kind,
        "status": status,
        "source_path": canonicalize_path(source),
        "destination_path": canonicalize_path(destination),
        "source_size_bytes": str(source.stat().st_size),
        "destination_size_bytes": str(destination.stat().st_size),
        "source_sha256": source_sha256,
        "destination_sha256": destination_sha256,
    }


def _resolve_sample_id_column(rows: list[dict[str, str]]) -> str:
    candidates = ("sample_id", "pdb_id")
    if not rows:
        raise ValueError("sample list is empty")
    available = set(rows[0].keys())
    for name in candidates:
        if name in available:
            return name
    raise ValueError(f"sample list must contain one of {candidates}, got {sorted(available)}")


def _collect_task3_asset_files(sample_root: Path) -> tuple[list[Path], list[tuple[str, str]]]:
    missing: list[tuple[str, str]] = []
    files: list[Path] = []
    pdb_files = sorted(sample_root.glob("protein_*.pdb"))
    if not pdb_files:
        missing.append(("protein_pdb", str(sample_root / "protein_*.pdb")))
    files.extend(pdb_files)

    pose_dirs = sorted(path for path in sample_root.iterdir() if path.is_dir() and path.name.startswith("poses_"))
    if not pose_dirs:
        missing.append(("ligand_spatial_dir", str(sample_root / "poses_*")))
    for pose_dir in pose_dirs:
        pose_files = sorted(path for path in pose_dir.rglob("*") if path.is_file())
        if not pose_files:
            missing.append(("ligand_spatial_files", str(pose_dir)))
        files.extend(pose_files)
    return files, missing


def export_task3_assets(
    *,
    task_name: str,
    sample_list_csv: str,
    source_pose_root: str,
    source_original_index_csv: str,
    dest_root: str,
    overwrite: bool = False,
    progress: bool = True,
) -> dict[str, object]:
    ensure_workspace()
    sample_list_path = Path(sample_list_csv).expanduser().resolve()
    if not sample_list_path.exists():
        raise FileNotFoundError(f"sample list csv not found: {sample_list_path}")
    source_pose_root_path = Path(source_pose_root).expanduser().resolve()
    if not source_pose_root_path.exists():
        raise FileNotFoundError(f"source pose root not found: {source_pose_root_path}")
    source_original_index_path = Path(source_original_index_csv).expanduser().resolve()
    target_root = Path(dest_root).expanduser().resolve()

    if overwrite and target_root.exists():
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True, exist_ok=True)
    samples_dir = target_root / "samples"
    index_dir = target_root / "index"
    samples_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    sample_rows = read_csv(sample_list_path)
    sample_id_key = _resolve_sample_id_column(sample_rows)
    sample_ids = []
    seen = set()
    for row in sample_rows:
        sample_id = row.get(sample_id_key, "").strip()
        if not sample_id or sample_id in seen:
            continue
        sample_ids.append(sample_id)
        seen.add(sample_id)

    copy_rows: list[dict[str, str]] = []
    missing_rows: list[dict[str, str]] = []
    checksum_mismatch_count = 0

    sample_bar = SimpleProgress(total=max(1, len(sample_ids)), label="task3-copy-samples", enabled=progress)
    for sample_id in sample_ids:
        source_sample_root = source_pose_root_path / sample_id
        if not source_sample_root.exists():
            missing_rows.append(
                {
                    "sample_id": sample_id,
                    "asset_kind": "sample_root",
                    "source_path": canonicalize_path(source_sample_root),
                    "reason": "source_sample_dir_missing",
                }
            )
            sample_bar.update(detail=f"{sample_id}:missing-root")
            continue

        asset_files, sample_missing = _collect_task3_asset_files(source_sample_root)
        for asset_kind, missing_path in sample_missing:
            missing_rows.append(
                {
                    "sample_id": sample_id,
                    "asset_kind": asset_kind,
                    "source_path": missing_path,
                    "reason": "asset_missing",
                }
            )
        for source_file in asset_files:
            relative_to_sample = source_file.relative_to(source_sample_root)
            destination_file = samples_dir / sample_id / relative_to_sample
            record = _copy_with_checksum(
                source=source_file,
                destination=destination_file,
                sample_id=sample_id,
                asset_kind="protein_pdb" if source_file.name.startswith("protein_") else "ligand_spatial",
                overwrite=overwrite,
            )
            if record["status"] != "ok":
                checksum_mismatch_count += 1
            copy_rows.append(record)
        sample_bar.update(detail=sample_id)
    sample_bar.close(detail="sample-copy-done")

    copied_original_index = ""
    if source_original_index_path.exists():
        destination_index_path = index_dir / source_original_index_path.name
        index_record = _copy_with_checksum(
            source=source_original_index_path,
            destination=destination_index_path,
            sample_id="__global__",
            asset_kind="original_index",
            overwrite=overwrite,
        )
        copy_rows.append(index_record)
        if index_record["status"] != "ok":
            checksum_mismatch_count += 1
        copied_original_index = canonicalize_path(destination_index_path)
    else:
        missing_rows.append(
            {
                "sample_id": "__global__",
                "asset_kind": "original_index",
                "source_path": canonicalize_path(source_original_index_path),
                "reason": "source_original_index_missing",
            }
        )

    copied_sample_list_path = index_dir / "sample_list_task2_100.csv"
    sample_list_record = _copy_with_checksum(
        source=sample_list_path,
        destination=copied_sample_list_path,
        sample_id="__global__",
        asset_kind="sample_list_index",
        overwrite=overwrite,
    )
    copy_rows.append(sample_list_record)
    if sample_list_record["status"] != "ok":
        checksum_mismatch_count += 1

    mapping_dir = artifact_dir("mapping", "data_processing", task_name)
    report_dir = artifact_dir("report", "data_processing", task_name)
    result_dir = artifact_dir("result", "data_processing", task_name)
    copy_records_csv = mapping_dir / "task3_copy_records.csv"
    missing_report_csv = report_dir / "task3_missing_report.csv"
    missing_report_md = report_dir / "task3_missing_report.md"
    manifest_json = target_root / "manifest.json"

    write_csv(
        copy_records_csv,
        copy_rows,
        [
            "sample_id",
            "asset_kind",
            "status",
            "source_path",
            "destination_path",
            "source_size_bytes",
            "destination_size_bytes",
            "source_sha256",
            "destination_sha256",
        ],
    )
    write_csv(
        missing_report_csv,
        missing_rows,
        ["sample_id", "asset_kind", "source_path", "reason"],
    )

    missing_by_kind: dict[str, int] = {}
    for row in missing_rows:
        missing_by_kind[row["asset_kind"]] = missing_by_kind.get(row["asset_kind"], 0) + 1

    md_lines = [
        "# Task3 缺失报告",
        "",
        f"- task_name: {task_name}",
        f"- sample_total: {len(sample_ids)}",
        f"- missing_total: {len(missing_rows)}",
        "",
        "## 缺失统计",
    ]
    if missing_by_kind:
        for kind in sorted(missing_by_kind):
            md_lines.append(f"- {kind}: {missing_by_kind[kind]}")
    else:
        md_lines.append("- 无缺失")
    md_lines.extend(
        [
            "",
            "## 明细文件",
            f"- CSV: {canonicalize_path(missing_report_csv)}",
        ]
    )
    missing_report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    copied_sample_set = {row["sample_id"] for row in copy_rows if row["sample_id"] != "__global__"}
    manifest_payload: dict[str, object] = {
        "task_name": task_name,
        "task": "task3_copy_assets_by_100_sample_list",
        "sample_list_csv": canonicalize_path(sample_list_path),
        "sample_list_count": len(sample_ids),
        "copied_sample_count": len(copied_sample_set),
        "copy_record_count": len(copy_rows),
        "missing_count": len(missing_rows),
        "checksum_mismatch_count": checksum_mismatch_count,
        "source_pose_root": canonicalize_path(source_pose_root_path),
        "source_original_index_csv": canonicalize_path(source_original_index_path),
        "dest_root": canonicalize_path(target_root),
        "copied_index_csv": copied_original_index,
        "copied_sample_list_csv": canonicalize_path(copied_sample_list_path),
        "copy_records_csv": canonicalize_path(copy_records_csv),
        "missing_report_csv": canonicalize_path(missing_report_csv),
        "missing_report_md": canonicalize_path(missing_report_md),
        "records": copy_rows,
        "missing": missing_rows,
    }
    write_json(manifest_json, manifest_payload)

    summary = {
        "task_name": task_name,
        "sample_list_count": len(sample_ids),
        "copied_sample_count": len(copied_sample_set),
        "copy_record_count": len(copy_rows),
        "missing_count": len(missing_rows),
        "checksum_mismatch_count": checksum_mismatch_count,
        "manifest_json": canonicalize_path(manifest_json),
        "copy_records_csv": canonicalize_path(copy_records_csv),
        "missing_report_csv": canonicalize_path(missing_report_csv),
        "missing_report_md": canonicalize_path(missing_report_md),
    }
    write_json(result_dir / "task3_copy_summary.json", summary)
    return summary
