"""Table 8: mean gate weight of each FA-QFormer pathway per video, and per video category.

collect: an ordinary LAVIS evaluation of a trained checkpoint with a hook on every gate MLP (hooks.py); writes
  OUT/gates.csv          one row per video: mean g over all query rows, frames, clips, layers and heads
  OUT/gates_layer_head.npz  ids, means [videos, layers, heads, 3] in my_nsa.PATHWAYS order (cmp, slc, win)
  and the usual LAVIS val metrics, a check that the checkpoint is the one meant.

    python -m torch.distributed.run --nproc_per_node=1 repro/analysis/gate_stats.py collect --out OUT \
        --cfg-path lavis/projects/malmm/cls_lvu.yaml --options <train.sh's options> \
        model.load_finetuned True model.finetuned CKPT run.evaluate True run.valid_splits "['val']" run.output_dir OUT

table: join gates.csv with classify_videos.py's video_categories.csv; writes OUT/table8.md and OUT/table8.tex.

    python repro/analysis/gate_stats.py table --gates OUT/gates.csv --categories repro/analysis/results/video_categories.csv --out OUT

--dry-run (with collect): a random tiny model on CPU and four fake videos instead of LAVIS, then table on made-up
categories, into OUT.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hooks  # noqa: E402

CATEGORIES = ("Action-heavy", "Dialog-heavy", "Scene-transition", "Static-scene", "Mixed-content")
COLUMNS = ("Global", "Local", "Salient")  # paper Table 8 order
INDEX = {name: hooks.PATHWAYS.index(p) for p, name in hooks.PATHWAY_NAMES.items()}


def write_gates(means, out):
    """means: {video: [layers, heads, 3]} -> gates.csv and gates_layer_head.npz."""
    os.makedirs(out, exist_ok=True)
    ids = sorted(means)
    stacked = np.stack([means[v] for v in ids])
    np.savez(os.path.join(out, "gates_layer_head.npz"), ids=np.array(ids), means=stacked, pathways=np.array(hooks.PATHWAYS))
    per_video = stacked.mean(axis=(1, 2))  # equal weight per layer and head
    with open(os.path.join(out, "gates.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("video_id",) + COLUMNS)
        for vid, g in zip(ids, per_video):
            w.writerow((vid,) + tuple(f"{g[INDEX[c]]:.6f}" for c in COLUMNS))
    return per_video


def table(gates_csv, categories_csv, out):
    gates = {r["video_id"]: [float(r[c]) for c in COLUMNS] for r in csv.DictReader(Path(gates_csv).read_text().splitlines())}
    category = {r["video_id"]: r["category"] for r in csv.DictReader(Path(categories_csv).read_text().splitlines())}
    unmatched = sorted(set(gates) - set(category))
    rows = []
    for cat in CATEGORIES:
        g = np.array([gates[v] for v in gates if category.get(v) == cat]).reshape(-1, len(COLUMNS)) * 100
        rows.append((cat, len(g), g.mean(axis=0) if len(g) else np.full(3, np.nan), g.std(axis=0) if len(g) else np.full(3, np.nan)))
    present = [r for r in rows if r[1]]
    # the paper's Average row is the mean of the category rows (31.5 = mean of 25.3, 18.7, 42.1, 38.9, 32.5)
    average = np.mean([r[2] for r in present], axis=0) if present else np.full(3, np.nan)

    md = ["| Video type | n | " + " | ".join(f"{c} (%)" for c in COLUMNS) + " |", "|---|---|" + "---|" * len(COLUMNS)]
    tex = [r"\begin{tabular}{lrccc}", r"\toprule", "Video type & $n$ & " + " & ".join(COLUMNS) + r" \\", r"\midrule"]
    for cat, n, mean, std in rows:
        md.append(f"| {cat} | {n} | " + " | ".join(f"{m:.1f} ± {s:.1f}" for m, s in zip(mean, std)) + " |")
        tex.append(f"{cat} & {n} & " + " & ".join(f"{m:.1f}" for m in mean) + r" \\")
    md.append("| Average (of the rows) | " + str(sum(r[1] for r in rows)) + " | " + " | ".join(f"{m:.1f}" for m in average) + " |")
    tex += [r"\midrule", "Average & & " + " & ".join(f"{m:.1f}" for m in average) + r" \\", r"\bottomrule", r"\end{tabular}"]
    md.append("")
    md.append(f"Mean ± std over videos of each video's mean gate weight. {len(gates)} videos with gates, "
              f"{len(unmatched)} without a category (left out).")
    os.makedirs(out, exist_ok=True)
    Path(out, "table8.md").write_text("\n".join(md) + "\n")
    Path(out, "table8.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))
    return rows, average


def dry_run(out):
    model = hooks.tiny_model("fa_qformer")
    recorder = hooks.GateRecorder(model, num_query_token=model.query_tokens.shape[1])
    videos = ["vid_a", "vid-b", "c_c", "d", "e"]
    hooks.tiny_eval(model, videos)
    write_gates(recorder.means(), out)
    cats = Path(out, "dry_categories.csv")
    with open(cats, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("video_id", "category"))
        for vid, cat in zip(videos, CATEGORIES):
            w.writerow((vid, cat))
    return table(Path(out, "gates.csv"), cats, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", required=True)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--cfg-path")
    c.add_argument("--options", nargs="+", default=[])
    t = sub.add_parser("table")
    t.add_argument("--gates", required=True)
    t.add_argument("--categories", required=True)
    t.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = os.path.abspath(args.out)

    if args.cmd == "table":
        return table(args.gates, args.categories, out)
    if args.dry_run:
        return dry_run(out)
    assert args.cfg_path, "--cfg-path is needed without --dry-run"
    # every rank would hook only its share of the videos
    assert int(os.environ.get("WORLD_SIZE", 1)) == 1, "run with --nproc_per_node=1"
    recorder, cfg = hooks.run_lavis_eval(
        args.cfg_path, args.options,
        lambda model: hooks.GateRecorder(model, num_query_token=model.query_tokens.shape[1]),
    )
    write_gates(recorder.means(), out)
    print(f"gates of {len(recorder.sums)} videos -> {out}/gates.csv")


if __name__ == "__main__":
    main()
