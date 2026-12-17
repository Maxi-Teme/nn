# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Compares the scaling runs of the `pretrain` example.

    uv run scripts/scaling_report.py [runs folder, default data/runs]

Reads `<run>/log.csv` and `<run>/summary.json` of every run, prints a table
of final validation loss against model size, fits a power law
`loss = a * params^-alpha` through the finished runs, and saves
`scaling.png` in the runs folder: validation loss over training tokens per
run (left) and final loss against parameters on log axes (right).
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path


def load_runs(root: Path) -> list[dict]:
    runs = []
    for log in sorted(root.glob("*/log.csv")):
        rows = list(csv.DictReader(log.open()))
        if not rows:
            continue
        summary_path = log.parent / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
        runs.append({
            "name": log.parent.name,
            "tokens": [int(r["tokens"]) for r in rows],
            "val": [float(r["val_loss"]) for r in rows],
            "hours": float(rows[-1]["hours"]),
            "summary": summary,
        })
    # Smallest model first.
    runs.sort(key=lambda r: r["summary"]["params"] if r["summary"] else math.inf)
    return runs


def fit_power_law(points: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Least squares on log(loss) = log(a) - alpha * log(params)."""
    if len(points) < 2:
        return None
    xs = [math.log(n) for n, _ in points]
    ys = [math.log(loss) for _, loss in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum(
        (x - mx) ** 2 for x in xs)
    return math.exp(my - slope * mx), -slope


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/runs")
    runs = load_runs(root)
    if not runs:
        sys.exit(f"no runs with a log.csv in {root}")

    print(f"| run | parameters | non-embedding | tokens | final val loss | hours |")
    print(f"|-----|-----------:|--------------:|-------:|---------------:|------:|")
    finished = []
    for run in runs:
        s = run["summary"]
        if s:
            finished.append((s["params"], s["final_val_loss"]))
            print(f"| {run['name']} | {s['params'] / 1e6:.2f} M | "
                  f"{s['non_embedding_params'] / 1e6:.2f} M | "
                  f"{s['tokens'] / 1e6:.1f} M | {s['final_val_loss']:.3f} | "
                  f"{s['hours']:.1f} |")
        else:
            print(f"| {run['name']} | (running) | | {run['tokens'][-1] / 1e6:.0f} M "
                  f"so far | {run['val'][-1]:.3f} (latest) | {run['hours']:.1f} |")

    fit = fit_power_law(finished)
    if fit:
        a, alpha = fit
        print(f"\npower law through {len(finished)} finished runs: "
              f"loss = {a:.2f} * params^{-alpha:.3f}")
        print("(each doubling of parameters multiplies the loss by "
              f"{2 ** -alpha:.3f})")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for run in runs:
        left.plot([t / 1e6 for t in run["tokens"]], run["val"], label=run["name"])
    left.set_xlabel("training tokens (millions)")
    left.set_ylabel("validation loss (nats per token)")
    left.set_title("Learning curves")
    left.legend()
    left.grid(alpha=0.3)

    if finished:
        params, losses = zip(*finished)
        right.scatter(params, losses, zorder=3)
        for run in runs:
            if run["summary"]:
                right.annotate(run["name"], (run["summary"]["params"],
                                             run["summary"]["final_val_loss"]),
                               textcoords="offset points", xytext=(6, 4))
        if fit:
            lo, hi = min(params) / 1.5, max(params) * 3
            xs = [lo * (hi / lo) ** (i / 50) for i in range(51)]
            right.plot(xs, [a * x ** -alpha for x in xs], "--",
                       label=f"fit: alpha = {alpha:.3f}")
            right.legend()
        right.set_xscale("log")
        right.set_yscale("log")
    right.set_xlabel("parameters")
    right.set_ylabel("final validation loss")
    right.set_title("Loss against model size (20 tokens per parameter)")
    right.grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = root / "scaling.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
