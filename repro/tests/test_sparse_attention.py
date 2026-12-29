"""CPU smoke tests for the patched FA-QFormer core modules.

Run from the repository root with:
    python3 repro/tests/test_sparse_attention.py -v
Dependencies are listed in repro/requirements-cpu-test.txt.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code" / "gpu-67"
MODEL_DIR = CODE_DIR / "lavis" / "models" / "blip2_models"


def _load_model_modules():
    # Avoid executing lavis/__init__.py (it imports the full LAVIS stack).
    for name in ("lavis", "lavis.models", "lavis.models.blip2_models"):
        mod = types.ModuleType(name)
        mod.__path__ = [str(CODE_DIR / name.replace(".", "/"))]
        sys.modules.setdefault(name, mod)

    spec = importlib.util.spec_from_file_location(
        "lavis.models.blip2_models.my_nsa", MODEL_DIR / "my_nsa.py"
    )
    my_nsa = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = my_nsa
    spec.loader.exec_module(my_nsa)

    spec = importlib.util.spec_from_file_location(
        "lavis.models.blip2_models.Qformer", MODEL_DIR / "Qformer.py"
    )
    qformer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = qformer
    spec.loader.exec_module(qformer)
    return my_nsa, qformer


def _load_mb_self_attention(qformer):
    """Extract MBBertSelfAttention from blip2.py without importing LAVIS."""
    source = (MODEL_DIR / "blip2.py").read_text(encoding="utf-8")
    start = source.index("class MBBertSelfAttention(BertSelfAttention):")
    end = source.index("#新的MBSelfAttention", start)
    class_source = source[start:end]
    namespace = {
        "torch": torch,
        "nn": nn,
        "math": math,
        "BertSelfAttention": qformer.BertSelfAttention,
        "memory_bank_compress": lambda *a, **k: None,
    }
    exec(compile(class_source, str(MODEL_DIR / "blip2.py"), "exec"), namespace)
    return namespace["MBBertSelfAttention"]


class SparseAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.my_nsa, cls.qformer = _load_model_modules()

    def test_gumbel_softmax_forward_and_grad(self):
        logits = torch.randn(2, 5, requires_grad=True)
        soft = self.my_nsa.gumbel_softmax_sample(logits, 0.7, hard=False)
        self.assertEqual(tuple(soft.shape), (2, 5))
        torch.testing.assert_close(soft.sum(-1), torch.ones(2))
        soft.square().mean().backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

        logits_hard = torch.randn(2, 5, requires_grad=True)
        hard = self.my_nsa.gumbel_softmax_sample(logits_hard, 0.7, hard=True)
        torch.testing.assert_close(hard.sum(-1), torch.ones(2))
        self.assertTrue(torch.all((hard == 0) | (hard == 1)))
        hard.square().mean().backward()
        self.assertTrue(torch.isfinite(logits_hard.grad).all())

    def _sparse_attention(self, use_diff_topk=False):
        torch.manual_seed(0)
        return self.my_nsa.SparseAttention(
            dim=32,
            dim_head=8,
            heads=4,
            sliding_window_size=4,
            compress_block_size=4,
            compress_block_sliding_stride=4,
            selection_block_size=8,
            num_selected_blocks=2,
            causal=True,
            use_triton_kernel=False,
            use_diff_topk=use_diff_topk,
        )

    def test_sparse_attention_cpu_fallback_train_eval(self):
        x = torch.randn(2, 16, 32)
        for train in (False, True):
            sa = self._sparse_attention()
            sa.train(train)
            x_in = x.clone().requires_grad_(True)
            out = sa(x_in)
            self.assertEqual(tuple(out.shape), (2, 16, 32))
            self.assertTrue(torch.isfinite(out).all())
            out.square().mean().backward()
            gate_grad = sum(
                p.grad.abs().sum().item()
                for p in sa.gate_mlps.parameters()
                if p.grad is not None
            )
            self.assertGreater(gate_grad, 0.0)

    def test_eval_diff_topk_parity(self):
        sa_legacy = self._sparse_attention(use_diff_topk=False).eval()
        sa_diff = self._sparse_attention(use_diff_topk=True).eval()
        sa_diff.load_state_dict(sa_legacy.state_dict())
        x = torch.randn(2, 16, 32)
        with torch.no_grad():
            out_legacy = sa_legacy(x)
            out_diff = sa_diff(x)
        torch.testing.assert_close(out_diff, out_legacy)

    def test_frame_aware_embedding_returns_original_without_compute(self):
        cfg = types.SimpleNamespace(
            hidden_size=32,
            max_frame_position=8,
            num_attention_heads=2,
            attention_probs_dropout_prob=0.0,
        )
        module = self.qformer.FrameAwareEmbedding(cfg).eval()
        called = []
        module.visual_projection.register_forward_hook(lambda *a: called.append("proj"))
        module.inter_frame_attention.register_forward_hook(lambda *a: called.append("ifa"))
        visual = torch.randn(1, 3, 4, 1408)
        with torch.no_grad():
            out = module(visual)
        self.assertTrue(torch.equal(out, visual))
        self.assertEqual(out.data_ptr(), visual.data_ptr())
        self.assertEqual(called, [])

    def test_bertmodel_skips_discarded_alignment(self):
        from transformers import BertConfig

        cfg = BertConfig(
            hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=64,
            max_position_embeddings=64,
            vocab_size=100,
        )
        cfg.encoder_width = 1408
        cfg.add_cross_attention = True
        cfg.cross_attention_freq = 1
        cfg.query_length = 4
        cfg.use_triton_kernel = False
        model = self.qformer.BertModel(cfg, add_pooling_layer=False).eval()
        calls = []
        model.visual_text_alignment.register_forward_hook(lambda *a: calls.append(1))
        b, query_len, text_len, num_frames, tokens_per_frame = 1, 4, 5, 3, 4
        encoder = torch.randn(b, num_frames * tokens_per_frame, 1408)
        inputs = {
            "input_ids": torch.randint(0, 100, (b, text_len)),
            "query_embeds": torch.randn(b, query_len, 32),
            "encoder_hidden_states": encoder,
            "encoder_attention_mask": torch.ones(b, num_frames * tokens_per_frame, dtype=torch.long),
            "frame_ids": torch.arange(num_frames).unsqueeze(0),
            "num_frames": num_frames,
            "visual_embeds": encoder.view(b, num_frames, tokens_per_frame, 1408),
            "enable_frame_aware": True,
            "enable_alignment": True,
        }
        with torch.no_grad():
            out = model(**inputs)
        self.assertEqual(tuple(out.last_hidden_state.shape), (b, query_len + text_len, 32))
        self.assertTrue(torch.isfinite(out.last_hidden_state).all())
        self.assertEqual(calls, [])
        self.assertIn("frame_aware_visual", out.frame_aware_outputs)

    def test_mb_cross_attention_applies_encoder_mask(self):
        MB = _load_mb_self_attention(self.qformer)
        cfg = types.SimpleNamespace(
            hidden_size=32,
            num_attention_heads=2,
            attention_probs_dropout_prob=0.0,
            encoder_width=32,
            position_embedding_type="absolute",
        )
        torch.manual_seed(0)
        attn = MB(cfg, is_cross_attention=True).eval()
        hidden = torch.randn(1, 4, 32)
        enc_a = torch.randn(1, 6, 32)
        enc_b = enc_a.clone()
        enc_b[:, 0] += 100.0
        mask = torch.zeros(1, 1, 1, 6)
        mask[..., 0] = -10000.0
        with torch.no_grad():
            out_a = attn(hidden, encoder_hidden_states=enc_a, encoder_attention_mask=mask)[0]
            out_b = attn(hidden, encoder_hidden_states=enc_b, encoder_attention_mask=mask)[0]
        torch.testing.assert_close(out_a, out_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
