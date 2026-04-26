from __future__ import annotations

import argparse
from pprint import pprint

from code.data_processing.placeholder_data import (
    build_features,
    bootstrap_placeholders,
    export_task3_assets,
    prepare_splits,
)


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    bootstrap = subparsers.add_parser(
        "bootstrap-placeholders",
        help="Generate internal placeholder raw data and placeholder backbone weights.",
    )
    bootstrap.add_argument("--task-name", required=True)
    bootstrap.add_argument("--drug-count", type=int, default=15)
    bootstrap.add_argument("--protein-count", type=int, default=15)
    bootstrap.add_argument("--seed", type=int, default=114514)
    bootstrap.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    bootstrap.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    bootstrap.set_defaults(handler=bootstrap_main)

    splits = subparsers.add_parser(
        "prepare-splits",
        help="Build the four internal split variants: random, protein_cluster, ligand_scaffold, coldboth.",
    )
    splits.add_argument("--task-name", required=True)
    splits.add_argument("--fold", type=int, default=1)
    splits.add_argument("--delta-g-only", action=argparse.BooleanOptionalAction, default=False)
    splits.add_argument("--sample-limit", type=int, default=0)
    splits.add_argument("--train-ratio", type=float, default=0.7)
    splits.add_argument("--val-ratio", type=float, default=0.15)
    splits.add_argument("--test-ratio", type=float, default=0.15)
    splits.add_argument("--task2-mode", action=argparse.BooleanOptionalAction, default=False)
    splits.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    splits.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    splits.set_defaults(handler=splits_main)

    features = subparsers.add_parser(
        "build-features",
        help="Convert placeholder raw samples into internal feature files and a feature index.",
    )
    features.add_argument("--task-name", required=True)
    features.add_argument("--fold", type=int, default=1)
    features.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    features.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    features.set_defaults(handler=features_main)

    task3 = subparsers.add_parser(
        "export-task3-assets",
        help="Copy Task3 assets by 100-sample list: pdb, ligand spatial files, and source index with checksums.",
    )
    task3.add_argument("--task-name", required=True)
    task3.add_argument(
        "--sample-list-csv",
        default="/root/DTA/github/mapping/data_processing/task2_delta_g_100/original_index_mapping.csv",
    )
    task3.add_argument(
        "--source-pose-root",
        default="/root/autodl-tmp/data/processed/multi_conf_pose",
    )
    task3.add_argument(
        "--source-original-index-csv",
        default="/DTA/map/pdbbind_data_address_map.csv",
    )
    task3.add_argument(
        "--dest-root",
        default="/root/DTA/github/data/raw/task3_assets",
    )
    task3.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    task3.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    task3.set_defaults(handler=task3_main)


def bootstrap_main(args: argparse.Namespace) -> int:
    result = bootstrap_placeholders(
        task_name=str(args.task_name),
        drug_count=int(args.drug_count),
        protein_count=int(args.protein_count),
        overwrite=bool(args.overwrite),
        seed=int(args.seed),
        progress=bool(args.progress),
    )
    pprint(result)
    return 0


def splits_main(args: argparse.Namespace) -> int:
    result = prepare_splits(
        task_name=str(args.task_name),
        fold=int(args.fold),
        delta_g_only=bool(args.delta_g_only),
        sample_limit=int(args.sample_limit),
        train_ratio=float(args.train_ratio),
        val_ratio=float(args.val_ratio),
        test_ratio=float(args.test_ratio),
        task2_mode=bool(args.task2_mode),
        overwrite=bool(args.overwrite),
        progress=bool(args.progress),
    )
    pprint(result)
    return 0


def features_main(args: argparse.Namespace) -> int:
    result = build_features(
        task_name=str(args.task_name),
        fold=int(args.fold),
        overwrite=bool(args.overwrite),
        progress=bool(args.progress),
    )
    pprint(result)
    return 0


def task3_main(args: argparse.Namespace) -> int:
    result = export_task3_assets(
        task_name=str(args.task_name),
        sample_list_csv=str(args.sample_list_csv),
        source_pose_root=str(args.source_pose_root),
        source_original_index_csv=str(args.source_original_index_csv),
        dest_root=str(args.dest_root),
        overwrite=bool(args.overwrite),
        progress=bool(args.progress),
    )
    pprint(result)
    return 0
