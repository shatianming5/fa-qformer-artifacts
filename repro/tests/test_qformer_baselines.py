"""CPU tests for the Q-Former attention baselines of qformer_baselines.py (`model.qformer_attn_type`).

Run from the repository root with:
    python3 repro/tests/test_qformer_baselines.py -v
Dependencies: repro/requirements-cpu-test.txt.
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sparse_attention as base  # noqa: E402  (imports the model files without the LAVIS stack)

blip2, vicuna = base.blip2, base.vicuna
baselines = sys.modules["lavis.models.blip2_models.qformer_baselines"]
NAMES = tuple(baselines.ATTENTION_TYPES)
CAUSAL = ("dense", "performer", "seer", "mminference")  # Longformer has no causal mode in transformers
FRAME = 16  # tokens per frame: two Seer blocks of 8, so frames start on block borders


def _attention(name, **overrides):
    torch.manual_seed(0)
    args = dict(seer_block_size=8, seer_topk_blocks=2, mminference_budget=16, mminference_calibration_calls=2,
                longformer_attention_window=8)
    config = base._bert_config(**{**args, **overrides})
    return base._randomize_zeros(baselines.ATTENTION_TYPES[name](config)).double()


def _calibrate(module, *args, **kwargs):
    """Eval mode, and MMInference has picked its head patterns."""
    module.eval()
    while isinstance(module, baselines.MMInferenceAttention) and not module.calibrated():
        module(*args, **kwargs)
    return module


def _frames(count):
    torch.manual_seed(2)
    return [torch.randn(2, FRAME, 32, dtype=torch.double) for _ in range(count)]


def _strict_performer():
    """
    performer_pytorch divides the key features by their max over all keys and then adds eps = 1e-4: the max cancels
    out of the attention, the eps does not, so a later key can still move earlier outputs (a property of the package,
    docs/baselines.md). Without the eps the causal prefix sums are exact.
    """
    import functools
    import performer_pytorch.performer_pytorch as performer

    return mock.patch.object(performer, "softmax_kernel", functools.partial(performer.softmax_kernel, eps=0.0))


class AttentionTests(base.TestCase):
    def test_output_shape_and_cache(self):
        for name in NAMES:
            for training in (True, False):
                with self.subTest(name=name, training=training):
                    attn = _attention(name).train(training)
                    frame, context = _frames(2)
                    out = attn(frame, context=context, mask=base._padding(2 * FRAME))
                    self.assertEqual(tuple(out.shape), (2, FRAME, 32))
                    self.assertTrue(out.isfinite().all())
                    out, cache = attn(frame, return_cache=True)
                    self.assertEqual(tuple(out.shape), (2, FRAME, 32))

    def test_no_token_sees_the_future(self):
        for name in CAUSAL:
            for training in (True, False):
                with self.subTest(name=name, training=training):
                    attn = _attention(name)
                    frame, context = _frames(2)
                    attn = attn.train() if training else _calibrate(attn, frame, context=context)
                    changed = frame.clone()
                    changed[:, -1] = torch.randn_like(changed[:, -1])  # a new token of the same scale
                    with _strict_performer():
                        a, b = attn(frame, context=context), attn(changed, context=context)
                    # at inference Seer's gate pools the queries of a block, and MMInference estimates its indices
                    # from all queries of the frame (MInference's last_q): a later query can change which earlier keys
                    # a query reads, never let it read a later key
                    seen = {"seer": 8, "mminference": 0}.get(name, FRAME - 1) if not training else FRAME - 1
                    self.assertSame(a[:, :seen], b[:, :seen])
                    self.assertDiffer(a[:, -1], b[:, -1])

    def test_padding_is_never_attended_to(self):
        # Performer masks the values only, as performer_pytorch.SelfAttention: padded keys stay in its normaliser
        for name in set(NAMES) - {"performer"}:
            for training in (True, False):
                with self.subTest(name=name, training=training):
                    attn = _attention(name)
                    frame, context = _frames(2)
                    mask = base._padding(2 * FRAME)
                    mask[:, FRAME] = True  # the global token of Longformer's frame
                    attn = attn.train() if training else _calibrate(attn, frame, context=context, mask=mask)
                    noise = torch.randn(2, 2 * FRAME, 32, dtype=torch.double) * 10 * ~mask[..., None]
                    a = attn(frame, context=context, mask=mask)
                    b = attn(frame + noise[:, FRAME:], context=context + noise[:, :FRAME], mask=mask)
                    self.assertSame(a[mask[:, FRAME:]], b[mask[:, FRAME:]])

    def test_memory_bank_is_the_earlier_part_of_one_sequence(self):
        # the bank passes earlier frames as context: the same as the last frame of the whole sequence
        for name in CAUSAL:
            for training in (True, False):
                with self.subTest(name=name, training=training):
                    attn = _attention(name).train(training)
                    frames, mask = _frames(3), base._padding(FRAME)
                    if not training:
                        _calibrate(attn, torch.cat(frames, 1), mask=mask.repeat(1, 3))
                    banked = blip2.apply_memory_bank(copy.deepcopy(attn), 3)
                    self.assertIsInstance(banked, blip2.MemoryBank)
                    for t, frame in enumerate(frames):
                        out = banked(frame, mask=mask)
                        full = attn(torch.cat(frames[: t + 1], dim=1), mask=mask.repeat(1, t + 1))[:, -FRAME:]
                        if name == "mminference" and not training:
                            continue  # its online estimate reads the last 64 queries, which differ between the calls
                        self.assertSame(out, full)

    def test_sparse_heads_cover_dense_at_a_full_budget(self):
        # with every block / every key in the budget, the sparse inference is dense attention over bank + frame
        dense = _attention("dense").eval()
        frames = _frames(3)
        context, frame = torch.cat(frames[:2], 1), frames[2]
        mask = base._padding(3 * FRAME)
        expected = dense(frame, context=context, mask=mask)
        for name, overrides in (("seer", {"seer_topk_blocks": 6}), ("mminference", {"mminference_budget": 6 * FRAME})):
            with self.subTest(name=name):
                attn = _attention(name, **overrides)
                attn.load_state_dict(dense.state_dict(), strict=False)
                _calibrate(attn, frame, context=context, mask=mask)
                self.assertSame(attn(frame, context=context, mask=mask)[mask[:, 2 * FRAME:]], expected[mask[:, 2 * FRAME:]])

    def test_sparse_inference_drops_keys(self):
        frames = _frames(3)
        context, frame = torch.cat(frames[:2], 1), frames[2]
        for name in ("seer", "mminference"):
            with self.subTest(name=name):
                attn = _calibrate(_attention(name), frame, context=context)
                dense = _attention("dense").eval()
                dense.load_state_dict(attn.state_dict(), strict=False)
                self.assertDiffer(attn(frame, context=context), dense(frame, context=context))
                if name == "mminference":
                    self.assertTrue(((attn.head_pattern >= 0) & (attn.head_pattern < 3)).all())

    def test_longformer_window_and_global_tokens(self):
        attn = _attention("longformer").eval()  # window 8: 4 keys on each side
        frame, context = _frames(2)
        out = attn(frame, context=context)
        far, near, first = context.clone(), context.clone(), context.clone()
        far[:, 3] += 10.0  # more than 4 tokens before every query and not global
        near[:, -2] += 10.0
        first[:, 0] += 10.0  # the global first token of the earlier frame
        self.assertSame(attn(frame, context=far)[:, 1:], out[:, 1:])  # only the frame's global token reads it
        self.assertDiffer(attn(frame, context=near)[:, :2], out[:, :2])
        self.assertDiffer(attn(frame, context=first)[:, -1], out[:, -1])

    def test_seer_gate_learns_from_the_attention_map(self):
        attn = _attention("seer").train()
        frame, context = _frames(2)
        out = attn(frame, context=context, mask=base._padding(2 * FRAME))
        self.assertTrue(attn.aux_loss.isfinite() and attn.aux_loss > 0)
        attn.aux_loss.backward()
        self.assertTrue(attn.gate_q.grad.any() and attn.gate_k.grad.any())
        self.assertIsNone(attn.query.weight.grad)  # the map is the teacher, the distillation never moves the attention
        out.sum().backward()
        self.assertTrue(attn.query.weight.grad.any())


class VideoModelTests(base.TestCase):
    """Every switch value in the real Blip2VicunaInstruct_MALMM, with a tiny BERT, ViT and language model."""

    def _model(self, attn_type, memory_bank_length=2):
        torch.manual_seed(0)
        words = "[PAD] [UNK] [CLS] [SEP] [MASK] what is this a cat dog runs".split()
        tokenizer = transformers.BertTokenizer
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)  # transformers prefers the local folder bert-base-uncased to the model hub
            Path("vocab.txt").write_text("\n".join(words))
            self.bert = transformers.BertForMaskedLM(base._bert_config(vocab_size=len(words), add_cross_attention=False))
            self.bert.save_pretrained("bert-base-uncased")
            tokenizer("vocab.txt").save_pretrained("bert-base-uncased")
            with (
                mock.patch.object(transformers, "LlamaTokenizer", tokenizer),
                mock.patch.object(blip2.Blip2Base, "init_vision_encoder", lambda *a: (base._FakeViT(), blip2.LayerNorm(1408))),
            ):
                try:
                    model = vicuna.Blip2VicunaInstruct_MALMM(
                        num_query_token=20, llm_model="bert-base-uncased", memory_bank_length=memory_bank_length,
                        use_triton_kernel=False, qformer_attn_type=attn_type,
                    )
                finally:
                    os.chdir(base.REPO_ROOT)
        return model

    def _video(self, num_frames):
        return base.VideoModelTests._video(self, num_frames)

    def test_default_is_fa_qformer(self):
        model = self._model("fa_qformer")
        self.assertTrue(all(isinstance(layer.attention.self, blip2.MBSparseAttention) for layer in model.Qformer.bert.encoder.layer))
        self.assertEqual(vicuna.Blip2VicunaInstruct_MALMM.__init__.__defaults__.count("fa_qformer"), 1)

    def test_every_baseline_loads_bert_trains_and_generates(self):
        for name in NAMES:
            with self.subTest(name=name):
                model = self._model(name).train()
                for layer, bert_layer in zip(model.Qformer.bert.encoder.layer, self.bert.bert.encoder.layer):
                    attention = layer.attention.self
                    self.assertIsInstance(attention, baselines.ATTENTION_TYPES[name])
                    self.assertIsInstance(attention, blip2.MemoryBank)
                    self.assertSame(attention.query.weight, bert_layer.attention.self.query.weight)
                    if name == "longformer":
                        self.assertSame(attention.query_global.weight, bert_layer.attention.self.query.weight)

                loss = model(self._video(5))["loss"]
                self.assertTrue(loss.isfinite())
                loss.backward()
                attention = model.Qformer.bert.encoder.layer[0].attention.self
                self.assertTrue(attention.query.weight.grad.any())
                if name == "seer":
                    self.assertTrue(attention.gate_q.grad.any())  # the distillation loss reaches the model loss

                model.eval()
                for _ in range(4):  # MMInference calibrates on the first eval calls
                    model.generate(self._video(5))
                if name == "mminference":
                    self.assertTrue((attention.head_pattern >= 0).all())
                for layer in model.Qformer.bert.encoder.layer:
                    self.assertEqual(layer.attention.self.query_memory_bank.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
