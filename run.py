from __future__ import annotations

import argparse

from code.data_processing.cli import register_subparser as register_data_processing
from code.training.cli import register_subparser as register_training
from code.evaluation.cli import register_subparser as register_evaluation
from code.inference.cli import register_subparser as register_inference
from code.reporting.cli import register_subparser as register_reporting


REGISTRATIONS = (
    register_data_processing,
    register_training,
    register_evaluation,
    register_inference,
    register_reporting,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Self-contained EvoTopo-EviDTI placeholder workspace with an internal end-to-end demo pipeline."
    )
    subparsers = parser.add_subparsers(dest="command")
    for register in REGISTRATIONS:
        register(subparsers)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
