from __future__ import annotations

import argparse
from pprint import pprint

from code.common.paths import DEFAULT_FEATURE_INDEX_CSV
from code.common.task1_compat import strategy_cli_choices
from code.inference.predict import predict_samples


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("predict-samples", help="Run inference with a trained placeholder model checkpoint.")
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--feature-index-csv", default="")
    parser.add_argument("--strategy", default="random", choices=list(strategy_cli_choices()))
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--split-name", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.set_defaults(handler=main)


def main(args: argparse.Namespace) -> int:
    feature_index = str(args.feature_index_csv) if args.feature_index_csv else str(DEFAULT_FEATURE_INDEX_CSV)
    result = predict_samples(
        task_name=str(args.task_name),
        checkpoint_path=str(args.checkpoint_path),
        feature_index_csv=feature_index,
        strategy=str(args.strategy),
        fold=int(args.fold),
        split_name=str(args.split_name),
        batch_size=max(1, int(args.batch_size)),
    )
    pprint(result)
    return 0
