"""Command line: run the baselines and print the leaderboard."""

from __future__ import annotations

import argparse
import csv
import sys

from .baselines import fit_all
from .metrics import evaluate
from .tasks import diseases, leave_one_disease_out, load_tasks

__all__ = ["leaderboard", "main"]


def leaderboard(tasks, n_boot: int = 1000):
    """Scores every baseline, each fitted without the disease it is tested on.

    Args:
        tasks: Tasks of the benchmark.
        n_boot: Resamples for the confidence intervals.

    Returns:
        list[tuple[str, Result]]: Each baseline and its score, best first.

    Examples:
        >>> rows = leaderboard(load_tasks()[:80], n_boot=0)  # doctest: +SKIP
        >>> rows[0][0]  # doctest: +SKIP
        'fixed 20-day gap'
    """
    # Each disease is scored by models that never saw it, then the per-task
    # scores are pooled, so a disease counts for as many tasks as it has.
    held: dict[str, list] = {}
    for _disease, train, test in leave_one_disease_out(tasks):
        for model in fit_all(train):
            held.setdefault(model.name, []).append((model, test))
    rows = []
    for name, parts in held.items():
        merged = [t for _, test in parts for t in test]
        lookup = {id(t): model for model, test in parts for t in test}

        def pick(task, lookup=lookup):
            return lookup[id(task)](task)

        rows.append((name, evaluate(pick, merged, n_boot=n_boot)))
    return sorted(rows, key=lambda r: -r[1].mrr)


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``infectorbench`` command.

    Args:
        argv: Arguments, defaulting to the command line.

    Returns:
        int: Process exit status.

    Examples:
        >>> main(["summary"])  # doctest: +SKIP
        0
    """
    parser = argparse.ArgumentParser(prog="infectorbench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="describe the benchmark")
    board = sub.add_parser("leaderboard", help="score the built-in baselines")
    board.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
        help="resamples for the confidence interval; 0 to skip",
    )
    board.add_argument("--csv", help="also write the table here")
    args = parser.parse_args(argv)

    tasks = load_tasks()
    if args.command == "summary":
        trees = {t.tree for t in tasks}
        print(
            f"{len(tasks)} ranking tasks, {len(trees)} outbreaks, "
            f"{len(diseases(tasks))} diseases"
        )
        counts: dict[str, int] = {}
        for t in tasks:
            counts[t.disease] = counts.get(t.disease, 0) + 1
        for name, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"  {name:20s} {n:5d}")
        return 0

    rows = leaderboard(tasks, n_boot=args.bootstrap)
    width = max(len(name) for name, _ in rows)
    for name, result in rows:
        print(f"{name:{width}s}  {result}")
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["method", "mrr", "mrr_low", "mrr_high", "top1", "top5", "n"]
            )
            for name, r in rows:
                writer.writerow(
                    [
                        name,
                        f"{r.mrr:.4f}",
                        f"{r.mrr_ci[0]:.4f}",
                        f"{r.mrr_ci[1]:.4f}",
                        f"{r.top1:.4f}",
                        f"{r.top5:.4f}",
                        r.n_tasks,
                    ]
                )
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
