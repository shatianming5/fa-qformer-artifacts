"""
Baselines for the Q-Former self-attention, selected by `model.qformer_attn_type` (see `ATTENTION_TYPES`).

Each class is a drop-in for `my_nsa.SparseAttention` in `Qformer.BertAttention`: the same call
`forward(inp, cache=None, context=None, mask=None, return_cache=False)`, where `context` holds the
earlier frames of the query memory bank (`blip2.MemoryBank`) and `mask` is True for real tokens of
`context + inp`. Keys and values come from `context + inp`, outputs only for `inp`. The q / k / v
projections keep the names `query` / `key` / `value`, so the BERT and InstructBLIP weights load into
them. Sources, versions, licenses and every deviation from the original method: docs/baselines.md.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from transformers import LongformerConfig
from transformers.models.longformer.modeling_longformer import LongformerSelfAttention

from lavis.models.blip2_models.Qformer import BertSelfAttention


def visible(n, total, mask, device, causal=True):
    """[b or 1, 1, n, total]: which keys each of the last n tokens may attend to."""
    q_pos = torch.arange(total - n, total, device=device)[:, None]
    allowed = torch.arange(total, device=device) <= q_pos if causal else torch.ones(n, total, dtype=torch.bool, device=device)
    allowed = allowed[None, None]
    return allowed & mask[:, None, None, :] if mask is not None else allowed


def masked_attention(q, k, v, allowed):
    # an additive -1e4 like BERT's extended mask: a row without any allowed key averages instead of giving nan
    bias = torch.zeros(allowed.shape, dtype=q.dtype, device=q.device).masked_fill(~allowed, -1e4)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


class _Heads(nn.Module):
    """q / k / v projections with BERT's names, and head split / merge."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.num_attention_heads
        self.dim_head = config.hidden_size // self.heads
        self.query = nn.Linear(config.hidden_size, config.hidden_size)
        self.key = nn.Linear(config.hidden_size, config.hidden_size)
        self.value = nn.Linear(config.hidden_size, config.hidden_size)

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.dim_head)).transpose(1, 2)

    def merge(self, x):
        return x.transpose(1, 2).flatten(2)

    def qkv(self, inp, context, cache):
        if cache is not None:
            # shortcut: cached decoding inside a frame is only used by the Q-Former LM head, which the video models never call
            raise NotImplementedError(f"{type(self).__name__} has no cached decoding")
        tokens = torch.cat((context, inp), dim=1) if context is not None else inp
        return tokens, self.split(self.query(inp)), self.split(self.key(tokens)), self.split(self.value(tokens))


class DenseAttention(BertSelfAttention):
    """The original BertSelfAttention over the memory bank and the frame, with SparseAttention's causal and padding mask."""

    def __init__(self, config):
        super().__init__(config, is_cross_attention=False)

    def forward(self, inp, cache=None, context=None, mask=None, return_cache=False):
        past = cache
        if context is not None:
            past = (self.transpose_for_scores(self.key(context)), self.transpose_for_scores(self.value(context)))
        total = inp.shape[1] + (past[0].shape[2] if past is not None else 0)
        allowed = visible(inp.shape[1], total, mask, inp.device)
        out, cache = super().forward(inp, attention_mask=(~allowed) * -10000.0, past_key_value=past)
        return (out, cache) if return_cache else out


class PerformerAttention(_Heads):
    """FAVOR+ softmax kernel, causal prefix sums: performer_pytorch.FastAttention (1.1.4, MIT)."""

    def __init__(self, config):
        super().__init__(config)
        from performer_pytorch import FastAttention

        self.attention = FastAttention(self.dim_head, causal=True)  # nb_features = d ln d, as in the package

    def forward(self, inp, cache=None, context=None, mask=None, return_cache=False):
        if cache is not None:
            raise NotImplementedError("PerformerAttention has no cached decoding")
        tokens = torch.cat((context, inp), dim=1) if context is not None else inp
        # the prefix sums want as many queries as keys, so the bank tokens get queries too and their outputs are dropped
        q, k, v = (self.split(f(tokens)) for f in (self.query, self.key, self.value))
        if mask is not None:
            v = v.masked_fill(~mask[:, None, :, None], 0.0)  # as performer_pytorch.SelfAttention masks padding
        out = self.merge(self.attention(q, k, v)[:, :, -inp.shape[1]:])
        return (out, None) if return_cache else out


class LongformerAttention(LongformerSelfAttention):
    """transformers' LongformerSelfAttention (sliding window + global attention), global on the first token of each frame."""

    def __init__(self, config):
        window = getattr(config, "longformer_attention_window", 64)  # 32 on each side, as FA-QFormer's sliding window
        super().__init__(
            LongformerConfig(
                hidden_size=config.hidden_size,
                num_attention_heads=config.num_attention_heads,
                attention_probs_dropout_prob=config.attention_probs_dropout_prob,
                attention_window=[window],
            ),
            layer_id=0,
        )
        # BERT's projections load into query / key / value; the global ones start as copies, as in Longformer's conversion
        self._register_load_state_dict_pre_hook(self._copy_global_projections)

    @staticmethod
    def _copy_global_projections(state_dict, prefix, *args):
        for name in ("query", "key", "value"):
            for p in ("weight", "bias"):
                if f"{prefix}{name}.{p}" in state_dict:
                    state_dict.setdefault(f"{prefix}{name}_global.{p}", state_dict[f"{prefix}{name}.{p}"].clone())

    def forward(self, inp, cache=None, context=None, mask=None, return_cache=False):
        if cache is not None:
            raise NotImplementedError("LongformerAttention has no cached decoding")
        tokens = torch.cat((context, inp), dim=1) if context is not None else inp
        b, total, n = *tokens.shape[:2], inp.shape[1]
        pad = -total % (2 * self.one_sided_attn_window_size)

        # the transformers convention: -10000 not attended, 0 local, +10000 global; the bank holds frames of n tokens
        first = torch.arange(total, device=inp.device) % n == 0
        code = torch.where(first, 10000.0, 0.0).expand(b, total)
        if mask is not None:
            code = code.masked_fill(~mask, -10000.0)
        code = F.pad(code, (0, pad), value=-10000.0)
        is_global = code > 0
        out = super().forward(
            F.pad(tokens, (0, 0, 0, pad)),
            attention_mask=code,
            layer_head_mask=None,
            is_index_masked=code < 0,
            is_index_global_attn=is_global,
            is_global_attn=is_global.any().item(),
        )[0][:, total - n:total]
        return (out, None) if return_cache else out


class SeerAttention(_Heads):
    """
    SeerAttention prefill (microsoft/SeerAttention seer_attn/prefill_sparse, MIT): a gate that pools Q (avg) and K
    (max, min, avg) per block predicts block scores; in training the attention is dense and the gate learns from the
    2D max-pooled attention map (KL); at inference the top-k blocks per query block are attended to.
    """

    def __init__(self, config):
        super().__init__(config)
        self.block_size = getattr(config, "seer_block_size", 32)  # the smallest block of the official kernels
        self.topk = getattr(config, "seer_topk_blocks", 4)  # 128 keys per query, the budget of the other sparse baselines
        hidden = getattr(config, "seer_gate_hidden_size", 128)
        self.gate_q = nn.Parameter(torch.empty(self.heads, self.dim_head, hidden).normal_(std=config.initializer_range))
        self.gate_k = nn.Parameter(torch.empty(self.heads, 3 * self.dim_head, hidden).normal_(std=config.initializer_range))
        self.gate_scale = hidden ** -0.5
        self.aux_loss = None

    def pool(self, x, start, mask=None):
        """Per absolute block of positions start..: mean, max and min of the real rows (padding left out). x: b h n d."""
        lead = start % self.block_size
        pad = (lead, -(lead + x.shape[-2]) % self.block_size)
        real = torch.ones(1, x.shape[-2], dtype=torch.bool, device=x.device) if mask is None else mask
        real = F.pad(real[:, None], pad).unflatten(-1, (-1, self.block_size))[..., None]  # b 1 blocks size 1
        x = F.pad(x, (0, 0, *pad)).unflatten(-2, (-1, self.block_size))
        empty = ~real.any(-2)
        avg = x.masked_fill(~real, 0.0).sum(-2) / real.sum(-2).clamp(min=1)
        high = x.masked_fill(~real, -torch.inf).amax(-2).masked_fill(empty, 0.0)
        low = x.masked_fill(~real, torch.inf).amin(-2).masked_fill(empty, 0.0)
        return avg, high, low

    def forward(self, inp, cache=None, context=None, mask=None, return_cache=False):
        _, q, k, v = self.qkv(inp, context, cache)
        n, total = q.shape[-2], k.shape[-2]
        allowed = visible(n, total, mask, inp.device)

        # the gate is a side module, as on the frozen model of the paper: its inputs and its teacher are detached
        q_avg = self.pool(q.detach(), total - n, None if mask is None else mask[:, -n:])[0]
        k_blocks = torch.cat(self.pool(k.detach(), 0, mask), dim=-1)
        q_gate = torch.einsum("bhid,hdo->bhio", q_avg, self.gate_q)
        k_gate = torch.einsum("bhjc,hco->bhjo", k_blocks, self.gate_k)
        scores = q_gate @ k_gate.transpose(-1, -2) * self.gate_scale
        first_block = (total - n) // self.block_size
        q_block = torch.arange(total - n, total, device=inp.device) // self.block_size - first_block
        causal = torch.arange(k_blocks.shape[-2], device=inp.device) <= torch.arange(q_avg.shape[-2], device=inp.device)[:, None] + first_block
        scores = scores.masked_fill(~causal, -1e9)

        if self.training:
            # dense attention; the gate learns from the block max of its probabilities and never changes the output
            probs = (q @ k.transpose(-1, -2) * self.dim_head ** -0.5).masked_fill(~allowed, -1e4).softmax(-1)
            pooled = F.pad(probs, (0, -total % self.block_size)).unflatten(-1, (-1, self.block_size)).amax(-1)
            pooled = torch.zeros_like(scores, dtype=pooled.dtype).index_reduce_(-2, q_block, pooled, "amax")
            target = (pooled.float() / pooled.float().sum(-1, keepdim=True)).detach()
            self.aux_loss = F.kl_div(scores.float().log_softmax(-1), target, reduction="mean")  # torch.nn.KLDivLoss(), as the official
            out = probs @ v
        else:
            self.aux_loss = None
            picked = scores.topk(min(self.topk, scores.shape[-1]), dim=-1).indices
            blocks = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, picked, True) & causal
            blocks = blocks[:, :, q_block].repeat_interleave(self.block_size, dim=-1)[..., :total]
            out = masked_attention(q, k, v, allowed & blocks)
        out = self.merge(out)
        return (out, None) if return_cache else out


class MMInferenceAttention(_Heads):
    """
    MMInference (Li et al., ICML 2025, arXiv:2504.16083): every head has one of three intra-modality patterns,
    picked offline on one calibration sample by attention recall at a fixed budget, with indices estimated online:
    A-shape (sink + local), Vertical-Slash (MInference) and Grid (stride and phases searched on the estimated map).
    No code for the grid head is public (aka.ms/MMInference leads to microsoft/MInference, which has none), so it
    follows the paper; Vertical-Slash follows MInference's vertical_and_slash_kernel.
    """

    PATTERNS = ("a_shape", "vertical_slash", "grid")

    def __init__(self, config):
        super().__init__(config)
        self.budget = getattr(config, "mminference_budget", 128)  # keys per query, as SeerAttention's 4 blocks of 32
        self.calibration_calls = getattr(config, "mminference_calibration_calls", 20)  # one video until its bank is full
        self.register_buffer("head_pattern", torch.full((self.heads,), -1, dtype=torch.long))
        self.register_buffer("recall", torch.zeros(self.heads, len(self.PATTERNS)))
        self.register_buffer("calls", torch.zeros((), dtype=torch.long))

    def calibrated(self):
        # cached, so that a calibrated head costs no device sync per call
        if not getattr(self, "_calibrated", False):
            self._calibrated = bool((self.head_pattern >= 0).all())
        return self._calibrated

    def masks(self, q, k, allowed, q_mask=None):
        """[pattern, b, h, n, total] of each pattern at the budget, on the map estimated from the queries (last_q = n <= 64)."""
        n, total, device = q.shape[-2], k.shape[-2], q.device
        half = self.budget // 2
        key_pos = torch.arange(total, device=device)
        q_pos = torch.arange(total - n, total, device=device)[:, None]
        est = (q[:, :, -64:] @ k.transpose(-1, -2) * self.dim_head ** -0.5).masked_fill(~allowed[..., -64:, :], -1e4)
        est = est.float().softmax(-1)
        if q_mask is not None:
            est = est * q_mask[:, None, -64:, None]  # padded queries estimate nothing

        a_shape = (key_pos < self.budget // 8) | (q_pos - key_pos < self.budget - self.budget // 8)

        # vertical: the most attended keys plus the first ones; slash: the most attended diagonals plus the nearest
        vertical = est.sum(-2).index_fill(-1, key_pos[: half // 4], torch.inf)
        vertical = torch.zeros_like(vertical, dtype=torch.bool).scatter(-1, vertical.topk(min(half, total), -1).indices, True)
        offsets = (q_pos[-est.shape[-2]:] - key_pos).clamp(min=0)  # diagonal of every estimated (query, key) pair
        slash = torch.zeros(*est.shape[:2], total, device=device).scatter_add_(-1, offsets.flatten().expand(*est.shape[:2], -1), est.flatten(-2))
        slash = slash.index_fill(-1, key_pos[: half // 2], torch.inf)
        slash = torch.zeros_like(slash, dtype=torch.bool).scatter(-1, slash.topk(min(half, total), -1).indices, True)
        vertical_slash = vertical[:, :, None] | slash.gather(-1, (q_pos - key_pos).clamp(min=0).flatten().expand(*slash.shape[:2], -1)).view(*slash.shape[:2], n, total)

        # grid (Algorithm 1): per head the stride whose best phase has the highest mean estimated attention, then as
        # many top phases as fill half the budget; the strides are the frame length and its half and double
        grid = best = None
        for stride in sorted({max(1, n // 2), n, 2 * n}):
            phases = F.pad(est.sum(-2), (0, -total % stride)).view(*est.shape[:2], -1, stride).mean(-2)  # view(A, s)
            top = phases.topk(min(stride, max(1, half // math.ceil(total / stride))), -1).indices
            lines = torch.zeros_like(phases, dtype=torch.bool).scatter(-1, top, True)[..., key_pos % stride]
            score = phases.amax(-1, keepdim=True)
            grid, best = (lines, score) if grid is None else (torch.where(score > best, lines, grid), best.maximum(score))
        grid = grid[:, :, None] | (q_pos - key_pos < half)

        return torch.stack(torch.broadcast_tensors(a_shape, vertical_slash, grid)) & allowed

    def forward(self, inp, cache=None, context=None, mask=None, return_cache=False):
        _, q, k, v = self.qkv(inp, context, cache)
        allowed = visible(q.shape[-2], k.shape[-2], mask, inp.device)
        q_mask = None if mask is None else mask[:, -q.shape[-2]:]

        if self.training or not self.calibrated():
            # training is dense (MMInference changes inference only), and so are the calibration calls
            probs = (q @ k.transpose(-1, -2) * self.dim_head ** -0.5).masked_fill(~allowed, -1e4).softmax(-1)
            if not self.training:
                with torch.no_grad():
                    hit = (self.masks(q, k, allowed, q_mask) * probs).sum((-1, -2, 1)).float()  # [pattern, h]
                    self.recall += hit.t() / probs.sum((-1, -2, 0)).float()[:, None]
                    self.calls += 1
                    if self.calls == self.calibration_calls:
                        self.head_pattern.copy_(self.recall.argmax(-1))
            out = probs @ v
        else:
            masks = self.masks(q, k, allowed, q_mask)
            chosen = masks.gather(0, self.head_pattern.view(1, 1, -1, 1, 1).expand(1, *masks.shape[1:]))[0]
            out = masked_attention(q, k, v, chosen)
        out = self.merge(out)
        return (out, None) if return_cache else out


ATTENTION_TYPES = {
    "dense": DenseAttention,
    "performer": PerformerAttention,
    "longformer": LongformerAttention,
    "seer": SeerAttention,
    "mminference": MMInferenceAttention,
}
