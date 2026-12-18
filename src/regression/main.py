#!/usr/bin/env python3
"""CSE382 - End-to-End ML Project | command-line interface.

Task A (regression on ADR) is implemented here. The other tasks live in their
own modules; `--task` exists so their commands can be added to the same entry
point without a second CLI.

    python main.py analyze                      # EDA tables, leakage audit, figures
    python main.py train   --model random_forest # untuned baselines (train -> val)
    python main.py tune    --model random_forest # search on train (resumable)
    python main.py evaluate                     # one final pass over the test split
    python main.py finalize                     # rebuild tables/figures from metrics
    python main.py protocols                    # split-strategy robustness check
    python main.py ablate                       # leakage sensitivity of borderline columns
    python main.py predict                      # inference from saved artifacts
    python main.py all                          # analyze + train + tune + evaluate + protocols

Add `--data-path PATH` if the CSV is not at the path in config.yaml, or export
H2_DATA_PATH.
"""
from __future__ import annotations

import argparse
import sys

from src.regression.models import MODEL_ORDER
from src.regression.pipeline import (load_config, stage_ablate, stage_all,
                                     stage_analyze, stage_evaluate,
                                     stage_finalize, stage_protocols,
                                     stage_tune, stage_train)


def build_parser() -> argparse.ArgumentParser:
    # shared flags so `main.py --data-path X train` and
    # `main.py train --data-path X` both work
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS,
                        help="path to config.yaml")
    common.add_argument("--data-path", default=argparse.SUPPRESS,
                        help="override paths.data_path (or export H2_DATA_PATH)")
    common.add_argument("--task", default=argparse.SUPPRESS,
                        choices=["regression", "classification", "clustering"],
                        help="only 'regression' is implemented in this module")

    parser = argparse.ArgumentParser(description="CSE382 project CLI",
                                     parents=[common])
    parser.set_defaults(config="config.yaml", data_path=None, task="regression")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, text):
        return sub.add_parser(name, help=text, parents=[common])

    add("analyze", "EDA tables, leakage audit and figures")
    ev = add("evaluate", "final test-set evaluation and comparison tables")
    ev.add_argument("--model", nargs="+", default=["all"],
                    choices=MODEL_ORDER + ["all"])
    add("finalize", "rebuild comparison tables and figures from saved metrics")
    pr = add("protocols", "compare split protocols")
    pr.add_argument("--protocols", nargs="+", default=None,
                    choices=["temporal_grouped", "random_grouped",
                             "random_ungrouped"])
    ab = add("ablate", "drop debatable columns and compare")
    ab.add_argument("--experiments", nargs="+", default=None,
                    choices=["full_feature_set", "without_CustomerType",
                             "without_self_reported", "without_guest_history"])
    add("all", "analyze + train + tune + evaluate + protocols")

    for name, text in (("train", "fit untuned baselines"),
                       ("tune", "hyperparameter search")):
        p = add(name, text)
        p.add_argument("--model", nargs="+", default=["all"],
                       choices=MODEL_ORDER + ["all"])
        if name == "tune":
            p.add_argument("--budget-seconds", type=float, default=None,
                           help="stop after roughly this many seconds and "
                                "resume on the next run (checkpointed search)")

    pred = add("predict", "ADR prediction from saved artifacts")
    pred.add_argument("--input-csv", default=None,
                      help="CSV of bookings to score (raw H2 columns)")
    pred.add_argument("--demo-rows", type=int, default=5)
    pred.add_argument("--no-demo", action="store_true")
    return parser


def _models(requested: list[str]) -> list[str]:
    return MODEL_ORDER if "all" in requested else requested


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.task != "regression":
        print(f"task '{args.task}' is not implemented in this module; "
              f"see src/{args.task}/ for the owner's code.", file=sys.stderr)
        return 2

    cfg = load_config(args.config, args.data_path)
    if args.command == "analyze":
        stage_analyze(cfg)
    elif args.command == "train":
        stage_train(cfg, _models(args.model))
    elif args.command == "tune":
        stage_tune(cfg, _models(args.model), args.budget_seconds)
    elif args.command == "evaluate":
        stage_evaluate(cfg, _models(args.model))
    elif args.command == "finalize":
        stage_finalize(cfg)
    elif args.command == "protocols":
        stage_protocols(cfg, only=args.protocols)
    elif args.command == "ablate":
        stage_ablate(cfg, only=args.experiments)
    elif args.command == "all":
        stage_all(cfg)
    elif args.command == "predict":
        from src.regression.predict_regression import cli_predict
        cli_predict(cfg["paths"]["artifacts_dir"], args.input_csv,
                    0 if args.no_demo else args.demo_rows,
                    cfg["paths"]["data_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
