"""Figure 2(a), redone: accuracy per LongVideoBench duration group (15 s, 60 s, 600 s, 3600 s).

The MCQ scorer already scores each group (lavis/datasets/datasets/mcq_video_datasets.py: mcq_metrics writes
acc/duration_group/<g> and num/duration_group/<g> into the evaluation's <result>_metrics.json), so this only reads
those files, one per method:

    python repro/analysis/fig_duration_accuracy.py --out OUT FA-QFormer=<run>/result/val_epochbest_metrics.json \
        Dense=<...>_metrics.json MA-LMM=<...>_metrics.json

Writes OUT/fig2a_duration_accuracy.csv and .png.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

GROUPS = ("15", "60", "600", "3600")
LABELS = ("8-15 s", "15-60 s", "3-10 min", "15-60 min")  # LongVideoBench's duration groups


def read(path):
    m = json.loads(Path(path).read_text())
    missing = [g for g in GROUPS if f"acc/duration_group/{g}" not in m]
    assert not missing, f"{path}: no duration_group {missing}; was it scored by mcq_metrics on LongVideoBench?"
    return [(m[f"acc/duration_group/{g}"], m[f"num/duration_group/{g}"]) for g in GROUPS], m["acc"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("runs", nargs="+", help="label=metrics.json")
    args = p.parse_args(argv)
    runs = {label: read(path) for label, path in (r.split("=", 1) for r in args.runs)}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fig2a_duration_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("method", "duration_group", "accuracy", "questions"))
        for label, (groups, overall) in runs.items():
            for g, (acc, n) in zip(GROUPS, groups):
                w.writerow((label, g, f"{acc:.2f}", n))
            w.writerow((label, "all", f"{overall:.2f}", sum(n for _, n in groups)))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3))
    for label, (groups, _) in runs.items():
        ax.plot(range(len(GROUPS)), [a for a, _ in groups], marker="o", label=label)
    ax.set_xticks(range(len(GROUPS)), LABELS)
    ax.set(xlabel="LongVideoBench video duration", ylabel="accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig2a_duration_accuracy.png"), dpi=200)
    print(f"{len(runs)} runs -> {args.out}/fig2a_duration_accuracy.png")
    return runs


if __name__ == "__main__":
    main()
