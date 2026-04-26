from __future__ import annotations

import argparse
from pprint import pprint

from code.common.task1_compat import strategy_cli_choices
from code.reporting.pipeline import DemoPipelineConfig, run_demo_pipeline, workspace_summary


def register_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "run-demo-pipeline",
        help="Run the complete placeholder closed-loop pipeline inside github.",
    )
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--strategy", default="random", choices=list(strategy_cli_choices()))
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--drug-count", type=int, default=15)
    parser.add_argument("--protein-count", type=int, default=15)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(handler=run_pipeline_main)

    summary = subparsers.add_parser("workspace-summary", help="Show key artifact locations for a completed task.")
    summary.add_argument("--task-name", required=True)
    summary.set_defaults(handler=summary_main)


def run_pipeline_main(args: argparse.Namespace) -> int:
    cfg = DemoPipelineConfig(
        task_name=str(args.task_name),
        strategy=str(args.strategy),
        fold=int(args.fold),
        epochs=max(1, int(args.epochs)),
        batch_size=max(1, int(args.batch_size)),
        drug_count=max(3, int(args.drug_count)),
        protein_count=max(3, int(args.protein_count)),
        overwrite=bool(args.overwrite),
        progress=bool(args.progress),
    )
    result = run_demo_pipeline(cfg)
    pprint(result)
    return 0


def summary_main(args: argparse.Namespace) -> int:
    pprint(workspace_summary(str(args.task_name)))
    return 0
