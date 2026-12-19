"""Simple CLI for CSE382 Task A: City Hotel (H2) ADR Regression.

Commands:
    python main.py analyze
    python main.py train --model all          # or: linear_ridge, knn, random_forest, hist_gradient_boosting
    python main.py evaluate
    python main.py predict
    python main.py all
"""
import argparse

import data as cfg
from evaluate import MODEL_MODULES, evaluate_all
from predict import run_cli


def main():
    parser = argparse.ArgumentParser(description="CSE382 ADR Regression CLI")
    parser.add_argument("command", choices=["analyze", "train", "evaluate", "predict", "all"])
    parser.add_argument("--model", nargs="+", default=["all"],
                        choices=list(MODEL_MODULES) + ["all"])
    parser.add_argument("--data-path", default=cfg.DATA_PATH)
    parser.add_argument("--input-csv", default=None)
    parser.add_argument("--demo-rows", type=int, default=5)
    args = parser.parse_args()

    models = list(MODEL_MODULES) if "all" in args.model else args.model

    if args.command == "analyze":
        cfg.analyze(args.data_path)
    elif args.command == "train":
        dataset = cfg.prepare_data(args.data_path)
        for name in models:
            MODEL_MODULES[name].run(dataset)
    elif args.command == "evaluate":
        evaluate_all(args.data_path)
    elif args.command == "predict":
        run_cli(args.input_csv, args.demo_rows, args.data_path)
    elif args.command == "all":
        cfg.analyze(args.data_path)
        dataset = cfg.prepare_data(args.data_path)
        for name in models:
            MODEL_MODULES[name].run(dataset)
        evaluate_all(args.data_path)


if __name__ == "__main__":
    main()
