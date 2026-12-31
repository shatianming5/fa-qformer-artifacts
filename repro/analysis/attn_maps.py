"""Figures 3 and 5 from real models: Q-Former attention maps of a few videos.

fig3 (Dense baseline, model.qformer_attn_type dense): attention probabilities of the 32 queries over all keys (memory
  bank + current frame), mean over heads, per layer, for the chosen frames of each video.
  OUT/fig3_<video>.npz  keys "f<frame>_l<layer>" -> [queries, keys];  OUT/fig3_<video>.png  the --layer row of frames
fig5 (FA-QFormer, fa_qformer): the sliding-window path's softmax(q k^T / sqrt(d)) over its causal window, recomputed
  from LocalAttention's inputs, per layer and head, mean over the frames after the first.
  OUT/fig5_<video>.npy  [layers, heads, n, W + n] (rows: the frame's tokens, text then queries; columns: the W earlier
  tokens, then the frame's own);  OUT/fig5_<video>.png  the first --heads heads of --layer

Each run evaluates only clip 0 of the --videos it is given (LVU val ids), batch size 1:

    python -m torch.distributed.run --nproc_per_node=1 repro/analysis/attn_maps.py fig5 --out OUT --videos ID1,ID2 \
        --cfg-path lavis/projects/malmm/cls_lvu.yaml --options <train.sh's options> model.load_finetuned True \
        model.finetuned CKPT run.evaluate True run.valid_splits "['val']" run.batch_size_eval 1 run.output_dir OUT

--no-png: arrays only (the GPU environment has no matplotlib); then, anywhere with matplotlib:
    python repro/analysis/attn_maps.py fig5 --out OUT --plot-from
--dry-run: a random tiny model on CPU and two fake videos instead of LAVIS.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hooks  # noqa: E402


def save(fig, data, out):
    for vid, d in data.items():
        if fig == "fig3":
            np.savez(os.path.join(out, f"fig3_{vid}.npz"), **{f"f{f}_l{l}": m for (f, l), m in d.items()})
        else:
            np.save(os.path.join(out, f"fig5_{vid}.npy"), d.astype(np.float32))


def load(fig, out):
    """What save() wrote: {video: {(frame, layer): [Q, keys]}} or {video: [layers, heads, n, W + n]}."""
    data = {}
    for name in sorted(os.listdir(out)):
        vid, ext = name[len(fig) + 1:].rsplit(".", 1) if name.startswith(fig + "_") else (None, None)
        if ext == "npz":
            z = np.load(os.path.join(out, name))
            data[vid] = {tuple(int(x[1:]) for x in k.split("_")): z[k] for k in z.files}
        elif ext == "npy":
            data[vid] = np.load(os.path.join(out, name))
    return data


def plot(fig, data, out, layer, heads):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for vid, d in data.items():
        if fig == "fig3":
            l = layer % (1 + max(l for _, l in d))
            panels = [(d[f, l], f"frame {f + 1}, layer {l}", "key", "query") for f in sorted({f for f, _ in d})]
        else:
            l = layer % d.shape[0]
            panels = [(d[l, h], f"head {h}, layer {l}", "key (earlier W, then frame)", "query (frame)") for h in range(min(heads, d.shape[1]))]
        f, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3), squeeze=False)
        for ax, (m, title, x, y) in zip(axes[0], panels):
            ax.imshow(m, aspect="auto", cmap="viridis", interpolation="nearest")
            ax.set(title=title, xlabel=x, ylabel=y)
        f.tight_layout()
        f.savefig(os.path.join(out, f"{fig}_{vid}.png"), dpi=150)
        plt.close(f)


def install(fig, frames):
    def make(model):
        if fig == "fig3":
            return hooks.DenseRecorder(model, model.query_tokens.shape[1], frames)
        return hooks.WindowRecorder(model)

    return make


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fig", choices=("fig3", "fig5"))
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--videos", default="", help="comma-separated LVU val video ids")
    p.add_argument("--frames", default="0,9,49,99", help="fig3: 0-based frames to keep")
    p.add_argument("--layer", type=int, default=-1, help="layer plotted (all are saved); -1 = last")
    p.add_argument("--heads", type=int, default=3, help="fig5: heads plotted")
    p.add_argument("--no-png", action="store_true", help="arrays only (an environment without matplotlib)")
    p.add_argument("--plot-from", action="store_true", help="only draw the PNGs from the arrays already in --out")
    p.add_argument("--cfg-path")
    p.add_argument("--options", nargs="+", default=[])
    args = p.parse_args(argv)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    frames = [int(f) for f in args.frames.split(",")]

    if args.plot_from:
        return plot(args.fig, load(args.fig, out), out, args.layer, args.heads)
    if args.dry_run:
        model = hooks.tiny_model("dense" if args.fig == "fig3" else "fa_qformer")
        recorder = install(args.fig, frames)(model)
        hooks.tiny_eval(model, ["vid_a", "vid-b"], num_frames=4, clips=1)
    else:
        assert args.cfg_path and args.videos, "--cfg-path and --videos are needed without --dry-run"
        assert int(os.environ.get("WORLD_SIZE", 1)) == 1, "run with --nproc_per_node=1"
        wanted = {f"{v}_0" for v in args.videos.split(",")}

        def select(dataset):
            dataset.data_list = [i for i in dataset.data_list if i in wanted]
            missing = wanted - set(dataset.data_list)
            assert not missing, f"not in the evaluated split: {sorted(missing)}"

        recorder, _ = hooks.run_lavis_eval(args.cfg_path, args.options, install(args.fig, frames), select)

    data = recorder.maps if args.fig == "fig3" else recorder.means()
    save(args.fig, data, out)
    if not args.no_png:
        plot(args.fig, data, out, args.layer, args.heads)
    print(f"{args.fig}: {len(data)} videos -> {out}")
    return recorder

if __name__ == "__main__":
    main()
