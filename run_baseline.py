"""Load a CSV, train the baseline model and print its score.

Usage: python run_baseline.py data.csv --target COLUMN [--task TASK]
"""

from __future__ import annotations

import argparse
import sys

from preflight.context import build_context
from preflight.errors import DatasetRejected
from preflight.io_load import load_csv
from preflight.modeling import evaluate
from preflight.profile import TASKS


def _fmt(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the PreFlight baseline on a CSV and print its score.")
    parser.add_argument("csv", help="path to a CSV file")
    parser.add_argument("--target", required=True, help="name of the target column")
    parser.add_argument("--task", choices=TASKS, help="override the inferred task")
    args = parser.parse_args()

    try:
        ctx = build_context(load_csv(args.csv), args.target, args.task)
    except DatasetRejected as exc:
        print(f"Rejected [{exc.reason}]: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Cannot read file: {exc}", file=sys.stderr)
        return 1

    result = evaluate(ctx.X, ctx.y, ctx.task, ctx.split)

    print(f"sha256    {ctx.sha256}")
    print(f"rows      {len(ctx.df)} used of {ctx.rows_uploaded} uploaded")
    print(f"features  {ctx.df.shape[1] - 1}")
    print(f"task      {ctx.task} {ctx.task_inference.evidence}")
    print(f"split     {ctx.split.mode}, seed {ctx.split.seed}")
    for note in ctx.notes:
        print(f"note      {note}")
    print()
    for name in result.folds[0].metrics:
        values = result.values(name)
        marker = "*" if name == result.metric else " "
        line = f"{marker} {name:<10}{_fmt(result.mean(name))}"
        if len(values) > 1:
            line += "   folds: " + " ".join(_fmt(v) for v in values)
        print(line)
    print(f"\n* primary metric; {len(result.folds)} model fit(s) in {result.seconds:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
