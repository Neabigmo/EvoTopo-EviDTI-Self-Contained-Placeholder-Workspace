from __future__ import annotations

import argparse
from pprint import pprint

from code.common.task1_compat import strategy_cli_choices
from code.training.train import TrainConfig, train_model


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "train-model",
        help="Train the internal placeholder EvoTopo-EviDTI surrogate model.",
    )
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--strategy", default="random", choices=list(strategy_cli_choices()))
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--feature-index-csv", default="")
    parser.add_argument("--backbone-path", default="")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=114514)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(handler=main)


def main(args: argparse.Namespace) -> int:
    cfg = TrainConfig(
        task_name=str(args.task_name),
        strategy=str(args.strategy),
        fold=int(args.fold),
        feature_index_csv=str(args.feature_index_csv) if args.feature_index_csv else TrainConfig(task_name="tmp").feature_index_csv,
        backbone_path=str(args.backbone_path) if args.backbone_path else TrainConfig(task_name="tmp").backbone_path,
        epochs=max(1, int(args.epochs)),
        batch_size=max(1, int(args.batch_size)),
        learning_rate=float(args.learning_rate),
        seed=int(args.seed),
        progress=bool(args.progress),
    )
    result = train_model(cfg)
    pprint(result)
    return 0
