"""CPU tests for repro/analysis (Table 8, Figures 2(a), 3, 5).

Run from the repository root with:
    python3 repro/tests/test_analysis.py -v
Dependencies: repro/requirements-cpu-test.txt plus av, webrtcvad-wheels, matplotlib (docs/analysis.md).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "repro" / "analysis"), str(Path(__file__).resolve().parent)]
import test_sparse_attention as base  # noqa: E402
import attn_maps  # noqa: E402
import classify_videos  # noqa: E402
import fig_duration_accuracy  # noqa: E402
import gate_stats  # noqa: E402
import hooks  # noqa: E402


def _write_video(path, frames, fps=10, audio=None, rate=16000):
    """frames: [T, H, W, 3] uint8; audio: int16 mono samples or None."""
    import av

    with av.open(str(path), "w") as c:
        vs = c.add_stream("mpeg4", rate=fps)
        vs.width, vs.height, vs.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        a = c.add_stream("aac", rate=rate, layout="mono") if audio is not None else None
        for x in frames:
            for pkt in vs.encode(av.VideoFrame.from_ndarray(x, format="rgb24")):
                c.mux(pkt)
        for pkt in vs.encode():
            c.mux(pkt)
        if a is not None:
            for i in range(0, len(audio), 1024):
                chunk = audio[i:i + 1024].astype(np.float32)[None] / 32768.0
                f = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
                f.sample_rate, f.pts = rate, i
                for pkt in a.encode(f):
                    c.mux(pkt)
            for pkt in a.encode():
                c.mux(pkt)


class ClassifyTests(unittest.TestCase):
    rules = json.loads(classify_videos.RULES_PATH.read_text())
    f = rules["features"]

    def test_features_of_synthetic_videos(self):
        rng = np.random.default_rng(0)
        T, H, W = 60, 72, 128  # 6 s at 10 fps
        static = np.full((T, H, W, 3), 120, np.uint8)
        moving = np.stack([np.roll(np.tile(np.linspace(0, 255, W, dtype=np.uint8)[None, :, None], (H, 1, 3)), 8 * t, axis=1) for t in range(T)])
        colours = rng.integers(0, 255, (6, 3))
        cuts = np.stack([np.broadcast_to(colours[t // 10], (H, W, 3)) for t in range(T)]).astype(np.uint8)  # a cut every second
        with tempfile.TemporaryDirectory() as d:
            for name, frames in (("static", static), ("moving", moving), ("cuts", cuts)):
                _write_video(Path(d, f"{name}.mp4"), frames)
            _write_video(Path(d, "silent.mp4"), static, audio=np.zeros(1024 * 94, np.int16))
            got = {n: classify_videos.features(Path(d, f"{n}.mp4"), None, self.f) for n in ("static", "moving", "cuts", "silent")}
        self.assertEqual(got["static"]["frames_sampled"], 12)  # 2 fps of 6 s
        self.assertAlmostEqual(got["static"]["duration_s"], 6.0, delta=0.2)
        self.assertLess(got["static"]["motion"], 0.01)
        self.assertGreater(got["moving"]["motion"], 0.1)
        self.assertEqual(got["static"]["cut_rate"], 0.0)
        self.assertAlmostEqual(got["cuts"]["cut_rate"], 50.0, delta=0.5)  # 5 cuts in 6 s
        self.assertLess(got["cuts"]["motion"], 0.01)  # the cuts are left out of the motion
        self.assertEqual((got["static"]["audio"], got["silent"]["audio"]), (0, 1))
        self.assertTrue(math.isnan(got["static"]["speech_ratio"]))
        self.assertEqual(got["silent"]["speech_ratio"], 0.0)

    def test_rules(self):
        # percentiles 95 / 5 of 10 videos: only the largest (smallest) value of a feature passes
        rules = {**self.rules, "high_percentile": 95, "low_percentile": 5}
        mid = [(0.30, 10, 0.40), (0.31, 11, 0.44), (0.32, 14, 0.45), (0.35, 15, 0.46), (0.36, 16, 0.47), (0.37, 17, float("nan"))]
        extremes = [(0.9, 12, 0.42), (0.33, 40, 0.43), (0.34, 13, 0.9), (0.01, 0, 0.41)]
        rows = [{"motion": m, "cut_rate": c, "speech_ratio": s} for m, c, s in extremes + mid]
        th = classify_videos.classify(rows, rules)
        self.assertEqual([r["category"] for r in rows],
                         ["Action-heavy", "Scene-transition", "Dialog-heavy", "Static-scene"] + ["Mixed-content"] * 6)
        self.assertEqual({r["rules_fired"] for r in rows[4:]}, {""})
        self.assertEqual(th["videos_with_audio"], 9)

        rows[0]["speech_ratio"] = 0.95  # now the most voiced video too: two rules, so Mixed
        classify_videos.classify(rows, rules)
        self.assertEqual((rows[0]["category"], rows[0]["rules_fired"]), ("Mixed-content", "Action-heavy+Dialog-heavy"))
        self.assertEqual(rows[2]["category"], "Mixed-content")

    def test_no_audio_means_no_dialog(self):
        rows = [{"motion": float(m), "cut_rate": 1.0, "speech_ratio": float("nan")} for m in range(8)]
        th = classify_videos.classify(rows, self.rules)
        self.assertIsNone(th["speech_ratio_P75"])
        self.assertNotIn("Dialog-heavy", {r["category"] for r in rows})


class GateTests(base.TestCase):
    def test_fixed_gate_values_reach_the_right_columns(self):
        model = hooks.tiny_model("fa_qformer")
        weights = torch.tensor([0.2, 0.3, 0.5])  # cmp, slc, win
        for attn in hooks.sparse_layers(model):
            for mlp in attn.gate_mlps:
                last = [m for m in mlp if isinstance(m, nn.Linear)][-1]
                nn.init.zeros_(last.weight)
                last.bias.data = weights.log().to(last.bias)
        recorder = hooks.GateRecorder(model, model.query_tokens.shape[1])
        hooks.tiny_eval(model, ["a_b", "c"], clips=2)
        means = recorder.means()
        self.assertEqual(set(means), {"a_b", "c"})  # clip ids '<video>_<start>' map back to the video
        layers = len(model.Qformer.bert.encoder.layer)
        self.assertEqual(recorder.rows["a_b"], 2 * 4 * model.query_tokens.shape[1])  # clips x frames x queries
        for m in means.values():
            self.assertEqual(m.shape, (layers, 2, 3))
            torch.testing.assert_close(torch.from_numpy(m), weights.double().expand(layers, 2, 3), rtol=0, atol=1e-6)
        with tempfile.TemporaryDirectory() as d:
            gate_stats.write_gates(means, d)
            row = next(csv.DictReader(Path(d, "gates.csv").read_text().splitlines()))
            self.assertEqual({k: round(float(row[k]), 6) for k in gate_stats.COLUMNS}, {"Global": 0.2, "Salient": 0.3, "Local": 0.5})

    def test_dry_run_and_table(self):
        with tempfile.TemporaryDirectory() as d:
            rows, average = gate_stats.main(["collect", "--dry-run", "--out", d])
            self.assertEqual([r[1] for r in rows], [1] * 5)
            for _, _, mean, _ in rows:
                self.assertAlmostEqual(mean.sum(), 100.0, places=6)
            self.assertAlmostEqual(average.sum(), 100.0, places=6)
            self.assertIn("| Average (of the rows) | 5 |", Path(d, "table8.md").read_text())
            self.assertIn(r"\bottomrule", Path(d, "table8.tex").read_text())

    def test_ablated_models_are_refused(self):
        model = hooks.tiny_model("fa_qformer")
        hooks.sparse_layers(model)[0].fixed_gates = True
        with self.assertRaisesRegex(AssertionError, "learned gates"):
            hooks.GateRecorder(model, 20)


class AttentionMapTests(base.TestCase):
    def test_window_probabilities_reproduce_the_sliding_window_output(self):
        attn = base._sparse_attention().eval()
        window = attn.sliding_window
        seen = []
        window.register_forward_pre_hook(lambda m, a, k: seen.append((a, k)), with_kwargs=True)
        window.register_forward_hook(lambda m, a, k, out: seen.append(out), with_kwargs=True)
        context, frame, mask = base._tokens(12), base._tokens(10), base._padding(22)
        attn(frame, context=context, mask=mask)
        (args, kwargs), out = seen
        q, k, v = args
        probs = hooks.WindowRecorder.window_probs(q, k, attn.sliding_window_size, kwargs["mask"])
        lead = q.shape[-2] - frame.shape[1]
        self.assertSame(torch.einsum("bhij,bhjd->bhid", probs.double(), v)[:, :, lead:], out[:, :, lead:])
        i, j = torch.meshgrid(torch.arange(q.shape[-2]), torch.arange(q.shape[-2]), indexing="ij")
        window = (j <= i) & (i - j <= attn.sliding_window_size)
        rows = (window & kwargs["mask"][:, None, None, :]).any(-1)  # a row whose window is all padding averages over all
        self.assertFalse(probs.masked_fill(window, 0)[rows.expand(probs.shape[:-1])].any())  # causal window only

    def test_fig5_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            recorder = attn_maps.main(["fig5", "--dry-run", "--out", d])
            m = np.load(Path(d, "fig5_vid_a.npy"))
            layers, heads, n, keys = m.shape
            self.assertEqual(keys, n + 32)  # the 32-token window before the frame, then the frame
            # tiny frames have 24 tokens < W = 32: frame 2 looks back 24, so only frames 3 and 4 have the full window
            self.assertEqual(recorder.frames["vid_a"][0], 2)
            np.testing.assert_allclose(m.sum(-1), 1.0, rtol=1e-5)
            self.assertFalse(np.triu(m[..., 32:], k=1).any())  # no query sees a later token of its frame
            png = Path(d, "fig5_vid_a.png")
            self.assertTrue(png.stat().st_size > 0)
            png.unlink()
            attn_maps.main(["fig5", "--out", d, "--plot-from"])  # the PNGs again, from the saved arrays
            self.assertTrue(png.exists())

    def test_fig3_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            attn_maps.main(["fig3", "--dry-run", "--no-png", "--out", d, "--frames", "0,3"])
            self.assertFalse(Path(d, "fig3_vid-b.png").exists())
            attn_maps.main(["fig3", "--out", d, "--plot-from"])
            maps = np.load(Path(d, "fig3_vid-b.npz"))
            self.assertEqual(sorted(maps)[:2], ["f0_l0", "f0_l1"])
            f0, f3 = maps["f0_l0"], maps["f3_l0"]
            self.assertEqual(f0.shape[0], 20)  # the queries
            self.assertGreater(f3.shape[1], f0.shape[1])  # frame 4 also sees the memory bank
            np.testing.assert_allclose(f3.sum(-1), 1.0, rtol=1e-5)
            self.assertTrue(Path(d, "fig3_vid-b.png").stat().st_size > 0)


class DurationFigureTests(unittest.TestCase):
    def test_reads_the_mcq_metrics(self):
        metrics = {"acc": 40.0, **{f"acc/duration_group/{g}": a for g, a in zip(fig_duration_accuracy.GROUPS, (50, 45, 40, 35))},
                   **{f"num/duration_group/{g}": 10 for g in fig_duration_accuracy.GROUPS}, "acc/question_category/x": 1}
        with tempfile.TemporaryDirectory() as d:
            Path(d, "m.json").write_text(json.dumps(metrics))
            fig_duration_accuracy.main(["--out", d, f"FA-QFormer={d}/m.json"])
            rows = list(csv.DictReader(Path(d, "fig2a_duration_accuracy.csv").read_text().splitlines()))
            self.assertEqual([r["accuracy"] for r in rows], ["50.00", "45.00", "40.00", "35.00", "40.00"])
            self.assertTrue(Path(d, "fig2a_duration_accuracy.png").exists())
            Path(d, "bad.json").write_text(json.dumps({"acc": 1}))
            with self.assertRaisesRegex(AssertionError, "duration_group"):
                fig_duration_accuracy.main(["--out", d, f"x={d}/bad.json"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
