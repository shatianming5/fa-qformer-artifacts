"""Forward hooks that read the Q-Former's attention during an ordinary LAVIS evaluation, shared by gate_stats.py and
attn_maps.py. Nothing in code/ is changed: the hooks sit on submodules that already exist.

- gates: `SparseAttention.gate_mlps[h]` returns g_t for head h, shape [B, N, 3] in my_nsa.PATHWAYS order
  (my_nsa.py:384, the `gate_weights` of the fused output).
- sliding window: the arguments of `SparseAttention.sliding_window` (LocalAttention, my_nsa.py:371), from which
  softmax(q k^T / sqrt(d)) over the causal window 0 <= i - j <= W is recomputed.
- dense: the input of `DenseAttention.dropout`, which BertSelfAttention applies to its attention probabilities only
  (Qformer.py, `attention_probs_dropped = self.dropout(attention_probs)`).

The queries come last in every Q-Former self-attention call (Qformer.py: an instruction goes before the queries), so
the last `num_query_token` rows are the query rows.
"""

from __future__ import annotations

import os
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code" / "gpu-67"
PATHWAYS = ("cmp", "slc", "win")  # my_nsa.PATHWAYS, the order of the gate MLP outputs
PATHWAY_NAMES = {"cmp": "Global", "slc": "Salient", "win": "Local"}  # paper Table 8 names


def video_of(question_id):
    """LVU evaluation items are clips '<youtube id>_<start s>'; YouTube ids may contain '_', the start never does."""
    return str(question_id).rsplit("_", 1)[0]


def sparse_layers(model):
    return [m for m in model.modules() if hasattr(m, "gate_mlps") and hasattr(m, "sliding_window")]


def dense_layers(model):
    from lavis.models.blip2_models.qformer_baselines import DenseAttention

    return [m for m in model.modules() if isinstance(m, DenseAttention)]


class Recorder:
    """Wraps model.generate so the hooks know which items of the batch they see."""

    def __init__(self, model):
        self.ids = None
        generate = model.generate

        def wrapped(samples, *args, **kwargs):
            self.ids = [str(i) for i in samples["question_id"]]
            try:
                return generate(samples, *args, **kwargs)
            finally:
                self.ids = None

        model.generate = wrapped


class GateRecorder(Recorder):
    """Sum of g_t over the query rows of every frame of every clip, per video, layer and head."""

    def __init__(self, model, num_query_token):
        super().__init__(model)
        layers = sparse_layers(model)
        assert layers, "no SparseAttention in the model: is model.qformer_attn_type fa_qformer?"
        for attn in layers:
            # the gates of an ablated model are renormalised or fixed after gate_mlps (my_nsa.py:381-387)
            assert attn.pathways == PATHWAYS and not attn.fixed_gates, "Table 8 needs the full model with learned gates"
        self.q = num_query_token
        self.shape = (len(layers), layers[0].heads, len(PATHWAYS))
        self.sums = defaultdict(lambda: np.zeros(self.shape))
        self.rows = defaultdict(int)  # query rows per (layer, head), the same for all of them
        for l, attn in enumerate(layers):
            for h, mlp in enumerate(attn.gate_mlps):
                mlp.register_forward_hook(self._hook(l, h))

    def _hook(self, layer, head):
        def hook(module, inputs, gates):
            if self.ids is None:
                return  # a call outside generate, e.g. training
            per_item = gates[:, -self.q:].double().sum(dim=1).cpu().numpy()  # [B, 3]
            for i, qid in enumerate(self.ids):
                vid = video_of(qid)
                self.sums[vid][layer, head] += per_item[i]
                if layer == 0 and head == 0:
                    self.rows[vid] += self.q

        return hook

    def means(self):
        """{video: [layers, heads, 3]} mean gate weight."""
        return {vid: s / self.rows[vid] for vid, s in self.sums.items()}


class WindowRecorder(Recorder):
    """Sliding-window probabilities of the current frame's tokens, per layer and head, averaged over the frames whose
    window reaches the full W tokens back (all but the first). Batch size 1."""

    def __init__(self, model):
        super().__init__(model)
        layers = sparse_layers(model)
        assert layers, "no SparseAttention in the model: is model.qformer_attn_type fa_qformer?"
        self.sums, self.frames, self.n = defaultdict(dict), defaultdict(lambda: defaultdict(int)), {}
        for l, attn in enumerate(layers):
            attn.register_forward_pre_hook(self._length(l), with_kwargs=True)  # the frame's token count
            attn.sliding_window.register_forward_pre_hook(self._hook(l, attn), with_kwargs=True)

    @staticmethod
    def window_probs(q, k, window, mask=None):
        """softmax(q k^T / sqrt(d)) over keys j with 0 <= i - j <= window, as LocalAttention(causal, exact_windowsize).
        q, k: [B, H, n, d] with as many queries as keys (the rows of the blank lead queries come out too)."""
        n = q.shape[-2]
        i, j = torch.arange(n)[:, None], torch.arange(n)[None]
        allowed = ((i - j >= 0) & (i - j <= window)).to(q.device)
        if mask is not None:
            allowed = allowed & mask[:, None, None, :]
        dtype = torch.promote_types(q.dtype, torch.float32)
        sim = torch.einsum("bhid,bhjd->bhij", q.to(dtype), k.to(dtype)) * q.shape[-1] ** -0.5
        return sim.masked_fill(~allowed, -torch.finfo(sim.dtype).max).softmax(dim=-1)

    def _hook(self, layer, attn):
        def hook(module, args, kwargs):
            if self.ids is None:
                return
            assert len(self.ids) == 1, "attn_maps needs run.batch_size_eval 1"
            q, k = args[0], args[1]  # [1, H, lead + n, d]: lead blank queries, then the frame's (my_nsa.py:371-376)
            lead = q.shape[-2] - self.n[layer]
            if lead < attn.sliding_window_size:
                return  # the first frame: nothing earlier to look back to
            probs = self.window_probs(q, k, attn.sliding_window_size, kwargs.get("mask"))[0, :, lead:]  # [H, n, W + n]
            vid = video_of(self.ids[0])
            s = self.sums[vid]
            s[layer] = s.get(layer, 0) + probs.double().cpu().numpy()
            self.frames[vid][layer] += 1

        return hook

    def _length(self, layer):
        def hook(module, args, kwargs):
            self.n[layer] = (args[0] if args else kwargs["inp"]).shape[1]

        return hook

    def means(self):
        """{video: [layers, heads, n, W + n]}."""
        return {vid: np.stack([s[l] / self.frames[vid][l] for l in sorted(s)]) for vid, s in self.sums.items()}


class DenseRecorder(Recorder):
    """Dense baseline: attention probabilities of the query rows over all keys (memory bank + frame), averaged over
    heads, for the chosen frames (0-based call index within a clip) of each layer. Batch size 1."""

    def __init__(self, model, num_query_token, frames):
        super().__init__(model)
        layers = dense_layers(model)
        assert layers, "no DenseAttention in the model: is model.qformer_attn_type dense?"
        self.q, self.want = num_query_token, set(frames)
        self.calls = defaultdict(int)  # self-attention calls of layer 0 per video: the frame index
        self.maps = defaultdict(dict)  # video -> {(frame, layer): [Q, keys]}
        for l, attn in enumerate(layers):
            attn.dropout.register_forward_pre_hook(self._hook(l))

    def _hook(self, layer):
        def hook(module, inputs):
            if self.ids is None:
                return
            assert len(self.ids) == 1, "attn_maps needs run.batch_size_eval 1"
            vid = video_of(self.ids[0])
            if layer == 0:
                self.calls[vid] += 1
            frame = self.calls[vid] - 1
            if frame in self.want:
                self.maps[vid][frame, layer] = inputs[0][0, :, -self.q:].float().mean(dim=0).cpu().numpy()

        return hook


# --- running ------------------------------------------------------------------------------------------------------


def run_lavis_eval(cfg_path, options, install, select=None):
    """evaluate.py's main() with `install(model)` before the evaluation and, if given, `select(dataset)` to cut each
    evaluated split down. Run it under torch.distributed.run, from anywhere."""
    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)  # relative paths in the configs, as train.sh does `cd $CODE`
    import evaluate as ev  # code/gpu-67/evaluate.py: its imports register the LAVIS builders, models and tasks

    cfg = ev.Config(types.SimpleNamespace(cfg_path=cfg_path, options=options))
    ev.init_distributed_mode(cfg.run_cfg)
    ev.setup_seeds(cfg)
    # evaluate.py's own main() predates this fork's logger and runner: set what train.py sets before them
    cfg.run_cfg.log_dir = cfg.run_cfg.output_dir
    for d in cfg.datasets_cfg.values():  # train.py:103; without it LVU loads the yaml's 10 frames, not the model's
        d['num_frames'] = cfg.model_cfg.num_frames
    ev.setup_logger(cfg.run_cfg.output_dir)
    task = ev.tasks.setup_task(cfg)
    datasets = task.build_datasets(cfg)
    if select is not None:
        for splits in datasets.values():
            for name in cfg.run_cfg.valid_splits:
                select(splits[name])
    model = task.build_model(cfg)
    recorder = install(model)
    ev.RunnerBase(cfg=cfg, job_id=ev.now(), task=task, model=model, datasets=datasets).evaluate(skip_reload=True)
    return recorder, cfg


def tiny_model(attn_type="fa_qformer"):
    """The real Blip2VicunaInstruct_MALMM with a random tiny BERT, ViT and language model, on CPU
    (repro/tests/test_sparse_attention.py, which imports the model files without the LAVIS stack)."""
    sys.path.insert(0, str(REPO_ROOT / "repro" / "tests"))
    import test_sparse_attention as base

    case = base.VideoModelTests("test_mixed_precision")
    model = base._randomize_zeros(case._model(memory_bank_length=2, qformer_attn_type=attn_type)).eval()
    case.doCleanups()
    return model


def tiny_eval(model, videos, num_frames=4, clips=2):
    """What task.evaluation does to the model: model.generate on each batch, here one clip per call."""
    torch.manual_seed(0)
    for vid in videos:
        for c in range(clips):
            model.generate(
                {"image": torch.randn(1, 3, num_frames, 4, 4), "prompt": ["what is this"], "question_id": [f"{vid}_{10 * c}"]},
                num_beams=1, max_length=2,
            )
