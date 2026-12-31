"""CPU tests for the patched FA-QFormer modules.

Run from the repository root with:
    python3 repro/tests/test_sparse_attention.py -v
Dependencies are listed in repro/requirements-cpu-test.txt.
"""

from __future__ import annotations

import copy
import importlib
import importlib.util
import itertools
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import transformers
from rotary_embedding_torch import RotaryEmbedding
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code" / "gpu-67"
KERNEL_MODULE = "lavis.models.blip2_models.triton_native_sparse_attention"
HAS_TRITON = importlib.util.find_spec("triton") is not None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    os.environ.setdefault("TRITON_INTERPRET", "1")  # read when triton is imported


class _BaseModel(nn.Module):
    device = property(lambda self: next(self.parameters()).device)


class _FakeViT(nn.Module):
    """Three patches of the real width (1408) for every 4x4 frame."""

    num_features = 1408

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, 3 * 1408)

    def forward(self, image):
        return self.proj(image.flatten(1)).view(len(image), 3, 1408)


class _FakeLLM(nn.Module):
    """Records what the Q-Former hands to the language model and turns it into a loss."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=16)
        self.resize_token_embeddings(1)

    def resize_token_embeddings(self, size):
        self.embedding = nn.Embedding(size, 16)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, reduction="mean", **kwargs):
        self.inputs = inputs_embeds
        loss = inputs_embeds.square().mean(dim=(1, 2))
        return types.SimpleNamespace(loss=loss if reduction == "none" else loss.mean())

    def generate(self, inputs_embeds, **kwargs):
        self.inputs = inputs_embeds
        return torch.zeros(len(inputs_embeds), 1, dtype=torch.long)


def _import_models():
    """Import the model files without lavis/__init__.py, which needs the full LAVIS stack."""
    for name in ("lavis", "lavis.common", "lavis.models", "lavis.models.blip2_models"):
        package = types.ModuleType(name)
        package.__path__ = [str(CODE_DIR / name.replace(".", "/"))]
        sys.modules[name] = package
    registry = types.SimpleNamespace(register_model=lambda name: lambda cls: cls)
    stubs = {
        "lavis.common.dist_utils": {"download_cached_file": None},
        "lavis.common.utils": {"is_url": None},
        "lavis.common.logger": {"MetricLogger": None},
        "lavis.common.registry": {"registry": registry},
        "lavis.models.base_model": {"BaseModel": _BaseModel},
        "lavis.models.eva_vit": {"create_eva_vit_g": None},
        "lavis.models.clip_vit": {"create_clip_vit_L": None},
        "lavis.models.blip2_models.modeling_llama": {"LlamaForCausalLM": _FakeLLM},
    }
    for name, attributes in stubs.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(attributes)
    return [
        importlib.import_module("lavis.models.blip2_models." + name)
        for name in ("my_nsa", "Qformer", "blip2", "blip2_vicuna_instruct")
    ]


my_nsa, qformer, blip2, vicuna = _import_models()


def _randomize_zeros(module):
    """Zero-initialised parameters would hide whatever they multiply."""
    for p in module.parameters():
        if p.requires_grad and not p.any():
            nn.init.normal_(p, std=0.1)
    return module


def _untrained(module):
    """Names of the trainable parameters whose gradient is missing or all zero."""
    return {
        name
        for name, p in module.named_parameters()
        if p.requires_grad and (p.grad is None or not p.grad.any())
    }


def _sparse_attention(**overrides):
    torch.manual_seed(0)
    args = {
        "dim": 32,
        "dim_head": 8,
        "heads": 4,
        "sliding_window_size": 4,
        "compress_block_size": 4,
        "compress_block_sliding_stride": 4,
        "selection_block_size": 8,
        "num_selected_blocks": 2,
        "causal": True,
    }
    return _randomize_zeros(my_nsa.SparseAttention(**{**args, **overrides})).double()


def _tokens(length):
    return torch.randn(2, length, 32, dtype=torch.double)


def _padding(length):
    mask = torch.rand(2, length) > 0.3
    mask[:, 0] = True
    return mask


def _seeded(module, *args, **kwargs):
    """Same Gumbel noise in every call."""
    torch.manual_seed(1)
    return module(*args, **kwargs)


def _bert_config(**overrides):
    args = {
        "hidden_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "vocab_size": 100,
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
        "encoder_width": 48,
        "add_cross_attention": True,
        "cross_attention_freq": 2,
        "query_length": 20,
        "use_triton_kernel": False,
    }
    return transformers.BertConfig(**{**args, **overrides})


class TestCase(unittest.TestCase):
    def assertSame(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-10)

    def assertDiffer(self, actual, expected):
        self.assertGreater((actual - expected).abs().max().item(), 1e-6)


class SparseAttentionTests(TestCase):
    def test_sparse_attention_cpu_fallback_train_eval(self):
        for train in (False, True):
            sa = _sparse_attention().float().train(train)
            output = sa(torch.randn(2, 16, 32))
            self.assertEqual(tuple(output.shape), (2, 16, 32))
            self.assertTrue(output.isfinite().all())
            output.square().mean().backward()
            self.assertTrue(any(p.grad.any() for p in sa.gate_mlps.parameters()))

    def test_every_parameter_is_trained(self):
        # 9 tokens leave one finished block, for which a softmax over the blocks alone would have no gradient
        for length in (9, 47):
            sa = _sparse_attention().train()
            sa(_tokens(length)).square().mean().backward()
            self.assertEqual(_untrained(sa), set())
            self.assertTrue(all(p.grad.isfinite().all() for p in sa.parameters() if p.requires_grad))

    def test_gates_are_soft_attention_weights(self):
        q, k, v = torch.randn(3, 2, 4, 6, 8, dtype=torch.double)
        gates, mask = torch.rand(2, 4, 6, 6, dtype=torch.double) + 0.5, torch.ones(6, 6, dtype=torch.bool).tril()
        weights = gates * mask * (q @ k.mT / 8**0.5).exp()
        self.assertSame(my_nsa.attend(q, k, v, mask, gates), weights @ v / weights.sum(dim=-1, keepdim=True))

    def test_diff_topk_changes_the_gradient_only(self):
        sa_hard, sa_diff = (_sparse_attention(use_diff_topk=diff) for diff in (False, True))
        x = _tokens(47)
        for train in (False, True):
            self.assertTrue(torch.equal(_seeded(sa_hard.train(train), x), _seeded(sa_diff.train(train), x)))

    def test_score_scale_trains_and_sharpens_the_selection(self):
        sa = _sparse_attention().train()
        self.assertEqual(sa.score_scale.item(), 1.0)  # step 0 picks as the code without the scale did
        sa(_tokens(48)).square().mean().backward()
        self.assertGreater(sa.score_scale.grad.abs().item(), 0.0)

        q, ck, q_pos = torch.randn(2, 4, 48, 8, dtype=torch.double), torch.randn(2, 4, 12, 8, dtype=torch.double), torch.arange(48)[:, None]

        def picks(scale, training, seed=0):
            sa.score_scale.data.fill_(scale)
            sa.train(training)
            torch.manual_seed(seed)
            with torch.no_grad():
                indices, picked, _ = sa.select_blocks(q, ck, q_pos, q_pos, None)
            return indices.masked_fill(~picked, -1).sort(dim=-1).values

        def agreement(scale):  # how often a Gumbel draw picks the same blocks as inference
            return sum((picks(scale, True, seed) == best).all(dim=-1).double().mean().item() for seed in range(20)) / 20

        best = picks(1.0, False)
        self.assertSame(picks(1e4, False), best)  # inference is the hard top-n of the same scaled scores
        self.assertLess(agreement(1.0), 0.9)
        self.assertLess(agreement(1.0), agreement(1e2))
        self.assertEqual(agreement(1e6), 1.0)

    def test_no_token_sees_the_future(self):
        x = _tokens(47)
        for stride, train in itertools.product((4, 2), (False, True)):
            sa = _sparse_attention(compress_block_sliding_stride=stride).train(train)
            for cut in (1, 7, 8, 9, 24, 46):
                changed = torch.cat((x[:, :cut], 3 * _tokens(47 - cut)), dim=1)
                self.assertSame(_seeded(sa, changed)[:, :cut], _seeded(sa, x)[:, :cut])

    def test_cached_and_context_calls_match_the_full_forward(self):
        for stride, mem_kv, selected in ((4, 1, 2), (2, 3, 2), (4, 1, 0)):
            sa = _sparse_attention(
                compress_block_sliding_stride=stride, num_compressed_mem_kv=mem_kv, num_selected_blocks=selected
            ).eval()
            for length, padded in itertools.product((1, 3, 8, 47), (False, True)):
                x = _tokens(length)
                mask = _padding(length) if padded else torch.ones(2, length, dtype=torch.bool)
                full = sa(x, mask=mask if padded else None)

                for chunk in (1, 5):
                    cache, outputs = None, []
                    for part in torch.arange(length).split(chunk):
                        part_mask = mask[:, : part[-1] + 1] if padded else None
                        output, cache = sa(x[:, part], cache=cache, mask=part_mask, return_cache=True)
                        outputs.append(output)
                    self.assertSame(torch.cat(outputs, dim=1)[mask], full[mask])

                old = length // 2
                output = sa(x[:, old:], context=x[:, :old], mask=mask if padded else None)
                self.assertSame(output[mask[:, old:]], full[:, old:][mask[:, old:]])

    def test_padding_is_never_attended_to(self):
        x, mask = _tokens(47), _padding(47)
        changed = torch.where(mask[..., None], x, 3 * _tokens(47))
        for causal, train in itertools.product((True, False), (False, True)):
            sa = _sparse_attention(causal=causal).train(train)
            self.assertSame(_seeded(sa, changed, mask=mask)[mask], _seeded(sa, x, mask=mask)[mask])

    def test_non_causal_mode(self):
        sa = _sparse_attention(causal=False).eval()
        x = _tokens(48)
        output, cache = sa(x, return_cache=True)
        self.assertDiffer(sa(torch.cat((x[:, :-1], _tokens(1)), dim=1))[:, 0], output[:, 0])
        with self.assertRaises(ValueError):
            sa(x, cache=cache)

    def test_triton_branch_matches_the_pytorch_path(self):
        calls = []

        def native_sparse_attend(q, k, v, block_size, indices, fmask, gates, kv_mask):
            """The kernel's attention one query at a time: its own block up to itself, and the selected blocks, scaled by their gates."""
            calls.append(q.shape[2])
            self.assertTrue(k.shape == v.shape and indices.shape == fmask.shape and block_size >= 16)
            offset = k.shape[2] - q.shape[2]
            gates = torch.ones_like(indices, dtype=q.dtype) if gates is None else gates
            kv_mask = torch.ones_like(k[:, 0, :, 0], dtype=torch.bool) if kv_mask is None else kv_mask
            out = []
            for b, h, i in itertools.product(*map(range, q.shape[:3])):
                position = offset + i
                tokens = list(range(position - position % block_size, position + 1))
                log_gates = [q.new_zeros(len(tokens))]
                for block, gate in zip(indices[b, h, i][fmask[b, h, i]].tolist(), gates[b, h, i][fmask[b, h, i]]):
                    tokens += range(block * block_size, (block + 1) * block_size)
                    log_gates.append(gate.log().expand(block_size))
                sim = k[b, h, tokens] @ q[b, h, i] * q.shape[-1] ** -0.5 + torch.cat(log_gates)
                sim = sim.masked_fill(~kv_mask[b, tokens], my_nsa.max_neg_value(sim))
                out.append(sim.softmax(dim=-1) @ v[b, h, tokens])
            return torch.stack(out).view(q.shape)

        kernel = types.ModuleType(KERNEL_MODULE)
        kernel.native_sparse_attend = native_sparse_attend
        blocks = {"compress_block_size": 8, "compress_block_sliding_stride": 8, "selection_block_size": 16}

        def run(model, train, *args, **kwargs):
            """The output for real tokens, and every gradient: the scoring MLPs only train through the gates."""
            model.train(train).zero_grad()
            output = _seeded(model, *args, **kwargs)
            output = output[kwargs["mask"][:, -output.shape[1]:]] if "mask" in kwargs else output
            output.square().sum().backward()
            return [output] + [p.grad for p in model.parameters() if p.grad is not None]

        length = 70
        x = _tokens(length)
        right_padded = torch.arange(length) < torch.tensor([[length], [41]])
        # right, left and inner padding, as text padding sits between the text and the queries
        masks = (torch.ones_like(right_padded), right_padded, right_padded.flip(1), _padding(length))
        with mock.patch.dict(sys.modules, {KERNEL_MODULE: kernel}):
            plain, triton = (_sparse_attention(use_triton_kernel=flag, **blocks) for flag in (False, True))
            for train, mask in itertools.product((False, True), masks):
                for actual, expected in zip(run(triton, train, x, mask=mask), run(plain, train, x, mask=mask), strict=True):
                    self.assertSame(actual, expected)
            # a query offset: the memory bank, and cached decoding
            for mask in masks:
                for actual, expected in zip(
                    run(triton, True, x[:, 40:], context=x[:, :40], mask=mask),
                    run(plain, True, x[:, 40:], context=x[:, :40], mask=mask),
                    strict=True,
                ):
                    self.assertSame(actual, expected)
            with torch.no_grad():
                _, cache = triton.eval()(x[:, :-1], mask=masks[2][:, :-1], return_cache=True)
                self.assertSame(triton(x[:, -1:], cache=cache, mask=masks[2]), plain.eval()(x, mask=masks[2])[:, -1:])
            self.assertEqual(calls, [length] * 8 + [length - 40] * 4 + [length - 1, 1])

        with mock.patch.dict(sys.modules, {KERNEL_MODULE: None}):
            with self.assertRaisesRegex(ImportError, "use_triton_kernel=False"):
                _sparse_attention(use_triton_kernel=True)


class AblationSwitchTests(TestCase):
    """The Table 6 switches: pathway subsets, fixed gates and random block selection."""

    def _pair(self, **overrides):
        # the same weights with and without the switches
        full = _sparse_attention().eval()
        ablated = _sparse_attention(**overrides).eval()
        ablated.load_state_dict(full.state_dict())
        return full, ablated

    def test_fixed_gates_are_the_learned_gates_at_equal_weights(self):
        x = _tokens(47)
        for pathways in (my_nsa.PATHWAYS, ("cmp", "win"), ("slc",)):
            learned, fixed = self._pair(pathways=pathways, fixed_gates=True)
            learned.pathways = fixed.pathways
            for mlp in learned.gate_mlps:  # softmax of zeros: equal weights, also after renormalising a subset
                nn.init.zeros_(mlp[2].weight), nn.init.zeros_(mlp[2].bias)
            self.assertSame(fixed(x), learned(x))

    def test_a_pathway_subset_is_the_gated_sum_of_its_pathways(self):
        x = _tokens(47)
        _, both = self._pair(pathways=("win", "cmp"), fixed_gates=True)
        self.assertEqual(both.pathways, ("cmp", "win"))
        outputs = [self._pair(pathways=(p,))[1](x) for p in both.pathways]
        self.assertSame(both(x), (outputs[0] + outputs[1]) / 2)
        self.assertDiffer(outputs[0], outputs[1])

    def test_random_selection_ignores_the_scores_and_the_future(self):
        x = _tokens(47)
        _, sa = self._pair(random_selection=True)
        sa.train()
        sa(x).square().mean().backward()
        untrained = _untrained(sa)
        self.assertTrue(untrained and all("block_representation_mlp" in n or "importance_score" in n for n in untrained))
        for cut in (8, 24, 46):
            changed = torch.cat((x[:, :cut], 3 * _tokens(47 - cut)), dim=1)
            self.assertSame(_seeded(sa, changed)[:, :cut], _seeded(sa, x)[:, :cut])
        sa.eval()
        self.assertDiffer(_seeded(sa, x), sa(x))  # inference picks change with the seed
        default = _sparse_attention().eval()
        self.assertSame(_seeded(default, x), default(x))

    def test_only_the_named_pathways_run(self):
        with self.assertRaises(AssertionError):
            _sparse_attention(pathways=("cmp", "dense"))
        _, sa = self._pair(pathways=("win",))
        with mock.patch.object(sa, "select_blocks", side_effect=AssertionError("selection ran")):
            self.assertTrue(sa(_tokens(47)).isfinite().all())

    def test_table7_configs_run(self):
        # repro/accuracy/ablation.sh rows ld4 ld16 k2 k8 w16 w64 on the Q-Former's sizes; 70 tokens are fewer than 8 blocks
        base = dict(dim=64, dim_head=16, heads=4, sliding_window_size=32, compress_block_size=8,
                    compress_block_sliding_stride=8, selection_block_size=16, num_selected_blocks=4, causal=True)
        for change in ({"compress_block_size": 4, "compress_block_sliding_stride": 4},
                       {"compress_block_size": 16, "compress_block_sliding_stride": 16},
                       {"num_selected_blocks": 2}, {"num_selected_blocks": 8},
                       {"sliding_window_size": 16}, {"sliding_window_size": 64}):
            sa = my_nsa.SparseAttention(**{**base, **change}).train()
            out = sa(torch.randn(2, 70, 64))
            self.assertTrue(out.isfinite().all(), change)
            out.square().mean().backward()


@unittest.skipUnless(HAS_TRITON, "triton is not installed")
class TritonKernelTests(TestCase):
    """The vendored kernel against the PyTorch path, compiled on a GPU, else run by Triton's interpreter on the CPU.

    The kernel computes in fp16, hence the tolerance on the relative error of the output and of every gradient: in the
    PyTorch path, rounding the q, k, v of the selected blocks to fp16 alone moves the scoring MLPs' gradients by up to
    3.6e-3 from an fp64 run, as those gradients sum terms that cancel; the kernel also rounds its probabilities and
    score gradients, and is off by up to 1.1e-2 (one query). kernel_fp32_check.py runs these tests with the kernel in
    fp32, to 1e-4. A wrong mask or gate gradient is off by far more.
    """

    TOLERANCE = 2e-2

    def _compare(self, length, context=0, padding=None, gates="selection", heads=2, dim_head=16, picks=2):
        """padding: None, "left", "right" or "inner" (in the second row).
        gates: None (inference), "selection" (the straight-through gates of training) or "random" (0.5 to 2)."""
        torch.manual_seed(length + context)
        options = dict(
            dim=heads * dim_head, dim_head=dim_head, heads=heads, sliding_window_size=32, compress_block_size=8,
            compress_block_sliding_stride=8, selection_block_size=16, num_selected_blocks=picks, causal=True,
        )
        triton = _randomize_zeros(my_nsa.SparseAttention(use_triton_kernel=True, **options)).to(DEVICE)
        plain = my_nsa.SparseAttention(**options).to(DEVICE)
        plain.load_state_dict(triton.state_dict())
        total = context + length
        x = 2 * torch.randn(2, total, heads * dim_head, device=DEVICE)
        position = torch.arange(total, device=DEVICE)
        mask = {
            None: None,
            "left": position >= torch.tensor([[0], [13]], device=DEVICE),
            "right": position < torch.tensor([[total], [total - 13]], device=DEVICE),
            "inner": torch.stack((position >= 0, (position < 5) | (position >= 13))),
        }[padding]

        calls, leaves = [], []
        attend = triton.native_sparse_attend
        triton.native_sparse_attend = lambda *args: calls.append(1) or attend(*args)

        results = []
        for model in (triton, plain):
            if gates == "random":
                select = model.select_blocks

                def random_gates(*args, select=select):
                    indices, picked, _ = select(*args)
                    values = 0.5 + 1.5 * torch.rand(indices.shape, generator=torch.Generator().manual_seed(0))
                    leaves.append(values.to(DEVICE).requires_grad_())
                    return indices, picked, torch.where(picked, leaves[-1], 1.0)

                model.select_blocks = random_gates
            inputs = x.clone().requires_grad_()
            torch.manual_seed(1)  # the same Gumbel noise
            with torch.set_grad_enabled(gates is not None):
                output = model.train(gates is not None)(
                    inputs[:, context:], context=inputs[:, :context] if context else None, mask=mask
                )
            self.assertTrue(output.isfinite().all())  # padding queries, too
            output = output[mask[:, context:]] if padding else output
            if gates is None:
                results.append([output])
                continue
            output.square().sum().backward()
            scored = leaves[-1] if gates == "random" else model.importance_score_function[0].weight
            self.assertTrue(scored.grad.any())
            results.append(
                [output, inputs.grad]
                + [p.grad for p in model.parameters() if p.grad is not None]
                + [leaf.grad for leaf in leaves[-1:]]
            )
        self.assertEqual(calls, [1])
        error = max(((a - b).norm() / b.norm()).item() for a, b in zip(*results, strict=True) if b.any())
        print(f"\n  {length} queries after {context}, padding {padding}, gates {gates}: {error:.1e}", end=" ", flush=True)
        self.assertLess(error, self.TOLERANCE)

    def test_kernel_without_offset_padding_or_gates(self):
        self._compare(17, gates=None)
        self._compare(64, gates=None)

    def test_kernel_query_offset(self):
        self._compare(24, context=40)  # the first query inside a block of 16
        self._compare(32, context=48)
        self._compare(1, context=69)  # one decoding step

    def test_kernel_padding_mask(self):
        for padding, context in itertools.product(("left", "right", "inner"), (0, 40)):
            self._compare(64 - context // 2, context=context, padding=padding)

    def test_kernel_gate_gradient(self):
        self._compare(64, gates="random")
        self._compare(40, context=40, padding="inner", gates="random")

    def test_kernel_qformer_config(self):
        """12 heads of 64, 4 blocks of 16, and a memory bank of 19 frames of 75 tokens."""
        config = dict(heads=12, dim_head=64, picks=4)
        self._compare(32, gates=None, **config)
        self._compare(75, **config)
        self._compare(75, context=1425, padding="inner", **config)
        self._compare(75, context=1425, padding="left", gates="random", **config)


class QformerTests(TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _run_on_frames(self, model, frames, bank_layout, **kwargs):
        """bank_layout: one row holds all frames of a video; otherwise every frame has its own row."""
        rows = len(frames) if bank_layout else len(frames) * frames.shape[1]
        return model(
            query_embeds=torch.linspace(-1.0, 1.0, 32, dtype=frames.dtype).expand(rows, 20, 32),
            encoder_hidden_states=frames.reshape(rows, -1, frames.shape[-1]),
            visual_embeds=frames,
            num_frames=frames.shape[1],
            **kwargs,
        ).last_hidden_state

    def test_frame_aware_embedding_reaches_the_queries(self):
        model = qformer.BertModel(_bert_config()).double().eval()
        frames = torch.randn(2, 3, 4, 48, dtype=torch.double)

        # starts as the identity (zero-initialised residual), and trains completely from the second step on
        for bank_layout in (True, False):
            plain = self._run_on_frames(model, frames, bank_layout, enable_frame_aware=False)
            self.assertSame(self._run_on_frames(model, frames, bank_layout), plain)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        self._run_on_frames(model, frames, True).square().mean().backward()
        optimizer.step()
        self._run_on_frames(model, frames, True).square().mean().backward()
        self.assertEqual(_untrained(model.frame_aware_embedding), set())

        for p in model.parameters():
            nn.init.normal_(p, std=0.2)
        for bank_layout in (True, False):
            plain = self._run_on_frames(model, frames, bank_layout, enable_frame_aware=False)
            self.assertDiffer(self._run_on_frames(model, frames, bank_layout), plain)

        # with a row per frame, only the inter-frame attention can carry frame 0 to the queries of frame 2 ...
        changed = frames.clone()
        changed[:, 0] += 1.0
        before, after = (self._run_on_frames(model, f, False).unflatten(0, (2, 3)) for f in (frames, changed))
        self.assertDiffer(after[:, 2], before[:, 2])

        # ... and it must not when frame 0 is padding
        mask = torch.tensor([[0.0], [1.0], [1.0]]).expand(3, 4).repeat(2, 1)
        before, after = (
            self._run_on_frames(model, f, False, encoder_attention_mask=mask).unflatten(0, (2, 3))
            for f in (frames, changed)
        )
        self.assertSame(after[:, 2], before[:, 2])

    def test_pre_fix_checkpoint_gives_a_warning(self):
        model = qformer.BertModel(_bert_config())
        state = model.state_dict()
        pre_fix = {name: value for name, value in state.items() if "output_projection" not in name}
        instruct_blip = {name: value for name, value in state.items() if "frame_aware" not in name}
        for checkpoint, warnings in ((pre_fix, 1), (state, 0), (instruct_blip, 0)):
            with mock.patch.object(qformer.logger, "warning") as warning:
                model.load_state_dict(checkpoint, strict=False)
            self.assertEqual(warning.call_count, warnings)

    def test_language_model_head_decodes_with_a_cache(self):
        # stage 1 of BLIP-2 (blip2_qformer.py): the image queries fill the cache, then the text goes on from it
        model = _randomize_zeros(qformer.BertLMHeadModel(_bert_config())).double().eval()
        queries = torch.randn(2, 20, 32, dtype=torch.double)
        image = {"encoder_hidden_states": torch.randn(2, 5, 48, dtype=torch.double)}
        text = torch.randint(1, 100, (2, 11))
        mask = torch.arange(31) < torch.tensor([[31], [27]])
        full = model(text, query_embeds=queries, attention_mask=mask.long(), **image).logits
        query_cache = model.bert(query_embeds=queries, use_cache=True, **image).past_key_values

        swap = torch.tensor([1, 0])
        for chunk in (1, 4, 11):
            cache, logits = model._reorder_cache(query_cache, swap), []
            for part in torch.arange(11).split(chunk):
                output = model(
                    text[swap][:, part],
                    attention_mask=mask[swap, : 20 + part[-1] + 1].long(),
                    past_key_values=cache,
                )
                cache = output.past_key_values
                logits.append(output.logits)
            self.assertSame(torch.cat(logits, dim=1)[mask[swap, 20:]], full[swap][mask[swap, 20:]])

        tokens, cache = text[:, :1], query_cache
        for _ in range(7):
            output = model(tokens[:, -1:], past_key_values=cache)
            cache = output.past_key_values
            tokens = torch.cat((tokens, output.logits[..., 1:].argmax(dim=-1) + 1), dim=1)
        generate = {"max_length": 8, "min_length": 8, "do_sample": False, "eos_token_id": 0, "pad_token_id": 0}
        generated = model.generate(input_ids=text[:, :1], query_embeds=queries, **image, **generate)
        self.assertEqual(generated.tolist(), tokens.tolist())


class MemoryBankTests(TestCase):
    def test_frames_form_one_causal_sequence(self):
        plain = _sparse_attention().eval()
        banked = blip2.apply_memory_bank(copy.deepcopy(plain), 3)
        frames, mask = [_tokens(20) for _ in range(6)], _padding(20)
        for t, frame in enumerate(frames):
            output = banked(frame, mask=mask)
            if t <= 3:  # up to three earlier frames fit into the bank unmerged
                full = plain(torch.cat(frames[: t + 1], dim=1), mask=mask.repeat(1, t + 1))
                self.assertSame(output[mask], full[:, -20:][mask])

            # merged frames are weighted by their number, so the average over the video never changes
            bank, size = banked.query_memory_bank, banked.compression_size
            self.assertEqual(tuple(bank.shape), (2, min(t + 1, 3), 20, 32))
            self.assertSame(size.sum(dim=1), torch.full((2, 20), t + 1.0))
            average = (bank * size[..., None]).sum(dim=1) / (t + 1)
            self.assertSame(average, torch.stack(frames[: t + 1]).mean(dim=0))

    def test_text_padding_of_earlier_frames_stays_hidden(self):
        torch.manual_seed(0)
        model = blip2.apply_memory_bank(qformer.BertModel(_bert_config()), 3).double().eval()
        text = torch.randint(1, 50, (2, 6))
        text_mask = torch.arange(6) < torch.tensor([[6], [2]])
        mask = torch.cat((text_mask, torch.ones(2, 20, dtype=torch.bool)), dim=1)  # the text goes before the queries
        frames = torch.randn(3, 2, 4, 48, dtype=torch.double)
        outputs = []
        for input_ids in (text, torch.where(text_mask, text, text + 50)):
            blip2.Blip2Base.reset_query_memory_bank(types.SimpleNamespace(Qformer=model))
            for frame in frames:
                output = model(
                    input_ids,
                    attention_mask=mask.long(),
                    query_embeds=torch.ones(2, 20, 32, dtype=torch.double),
                    encoder_hidden_states=frame,
                )
            outputs.append(output.last_hidden_state[mask])
        self.assertSame(*outputs)

    def test_cross_attention_keeps_the_encoder_mask(self):
        torch.manual_seed(0)
        attn = blip2.apply_memory_bank(qformer.BertSelfAttention(_bert_config(), is_cross_attention=True), 3).eval()
        hidden = torch.randn(1, 4, 32)
        enc_a = torch.randn(1, 6, 48)
        enc_b = enc_a.clone()
        enc_b[:, 0] += 100.0
        mask = torch.zeros(1, 1, 1, 6)
        mask[..., 0] = -10000.0
        out_a = attn(hidden, encoder_hidden_states=enc_a, encoder_attention_mask=mask)[0]
        out_b = attn(hidden, encoder_hidden_states=enc_b, encoder_attention_mask=mask)[0]
        torch.testing.assert_close(out_a, out_b)


class VideoModelTests(TestCase):
    """The real Blip2VicunaInstruct_MALMM and init_Qformer, with a tiny BERT, ViT and language model."""

    def _model(self, memory_bank_length, **kwargs):
        torch.manual_seed(0)
        words = "[PAD] [UNK] [CLS] [SEP] [MASK] what is this a cat dog runs".split()
        tokenizer = transformers.BertTokenizer
        self.addCleanup(os.chdir, os.getcwd())
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)  # transformers prefers the local folder bert-base-uncased to the model hub
            Path("vocab.txt").write_text("\n".join(words))
            self.bert = transformers.BertForMaskedLM(_bert_config(vocab_size=len(words), add_cross_attention=False))
            self.bert.save_pretrained("bert-base-uncased")
            tokenizer("vocab.txt").save_pretrained("bert-base-uncased")
            with (
                mock.patch.object(transformers, "LlamaTokenizer", tokenizer),
                mock.patch.object(
                    blip2.Blip2Base, "init_vision_encoder", lambda *args: (_FakeViT(), blip2.LayerNorm(1408))
                ),
            ):
                model = vicuna.Blip2VicunaInstruct_MALMM(
                    num_query_token=20,
                    llm_model="bert-base-uncased",
                    memory_bank_length=memory_bank_length,
                    use_triton_kernel=False,
                    **kwargs,
                )
            os.chdir(REPO_ROOT)
        return model

    def _video(self, num_frames):
        return {
            "image": torch.randn(2, 3, num_frames, 4, 4),
            "text_input": ["what is this", "what runs"],
            "prompt": ["what is this", "what runs"],
            "text_output": ["a cat", "a dog runs"],
        }

    def test_qformer_weights_after_loading_bert(self):
        model = self._model(memory_bank_length=2)
        self.assertTrue(all(p.isfinite().all() and p.abs().max() < 10 for p in model.Qformer.parameters()))
        frame_aware = model.Qformer.bert.frame_aware_embedding
        self.assertFalse(frame_aware.output_projection.weight.any())
        self.assertGreater(frame_aware.inter_frame_attention.in_proj_weight.std().item(), 0.05)
        for layer, bert_layer in zip(model.Qformer.bert.encoder.layer, self.bert.bert.encoder.layer):
            attention = layer.attention.self
            self.assertIsInstance(attention, blip2.MBSparseAttention)
            self.assertSame(attention.query.weight, bert_layer.attention.self.query.weight)
            self.assertSame(attention.rotary_emb.freqs, RotaryEmbedding(16).freqs)
            self.assertEqual(attention.score_scale.item(), 1.0)

    def test_the_text_branch_is_trained(self):
        for memory_bank_length in (2, 0):
            model = self._model(memory_bank_length).train()
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
            video = self._video(5)
            model(video)["loss"].backward()
            optimizer.step()
            optimizer.zero_grad()
            model(video)["loss"].backward()

            # the queries read the text, so only the text feed-forward of the last layer, whose output is dropped, stays untrained
            last = len(model.Qformer.bert.encoder.layer) - 1
            untrained = {name for name, _ in model.named_parameters() if re.search(rf"\.layer\.{last}\.(intermediate|output)\.", name)}
            self.assertTrue(any(".bert.embeddings.word_" in name for name, _ in model.named_parameters()))
            if memory_bank_length == 0:
                untrained.add("image_pe.weight")  # only the memory-bank branch of MA-LMM uses it
            self.assertEqual(_untrained(model), untrained)

    def test_every_call_starts_a_new_video(self):
        for memory_bank_length in (2, 0):
            model = _randomize_zeros(self._model(memory_bank_length)).eval()
            long, short = self._video(5), self._video(3)
            features = []
            for call in (model, model.generate, lambda video: model.predict_class(video, ["a cat", "a dog"])):
                call(long)
                expected = model.llm_model.inputs
                call(short)
                call(long)
                self.assertSame(model.llm_model.inputs, expected)
                features.append(expected[:, :20])
            torch.testing.assert_close(features[0], features[1])  # training and generation see the same video

            if memory_bank_length:
                for layer in model.Qformer.bert.encoder.layer:
                    attention = layer.attention.self
                    self.assertEqual(attention.query_memory_bank.shape[1], memory_bank_length)
                    self.assertTrue((attention.compression_size.sum(dim=1) == 5).all())

    def test_queries_read_the_question_of_their_frame(self):
        model, video = _randomize_zeros(self._model(memory_bank_length=2)).eval(), self._video(1)
        features = []
        for question in ("what is this", "what runs"):
            model({**video, "text_input": [question] * 2})
            features.append(model.llm_model.inputs[:, :20])  # the query features of the one frame
        self.assertDiffer(*features)  # one frame, so no memory bank can carry the question

    def test_attention_options_reach_every_layer(self):
        def settings(model):
            return {(a.pathways, a.fixed_gates, a.random_selection, a.sliding_window_size)
                    for a in (layer.attention.self for layer in model.Qformer.bert.encoder.layer)}

        options = {"pathways": "cmp,slc", "fixed_gates": True, "random_selection": True, "sliding_window_size": 16}
        self.assertEqual(settings(self._model(2, qformer_attn_options=options)), {(("cmp", "slc"), True, True, 16)})
        self.assertEqual(settings(self._model(2)), {(my_nsa.PATHWAYS, False, False, 32)})

    def test_an_image_input_is_refused(self):
        model = self._model(memory_bank_length=2)
        image = {**self._video(1), "image": torch.randn(2, 3, 4, 4)}
        for call in (model, model.generate):
            with self.assertRaisesRegex(ValueError, "videos of shape"):
                call(image)

    def test_mixed_precision(self):
        model = self._model(memory_bank_length=2).train()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(self._video(5))["loss"]
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
