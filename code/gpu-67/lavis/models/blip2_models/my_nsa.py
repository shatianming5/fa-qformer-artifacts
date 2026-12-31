from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn, arange, stack, cat
from torch.nn import Module

from local_attention import LocalAttention

from rotary_embedding_torch import RotaryEmbedding

# einstein notation
from einops import einsum, repeat, reduce
from einops.layers.torch import Rearrange

# b - batch
# h - heads
# n - sequence (token level or compressed)
# w - windows, for fine or compressed
# i, j - query / key sequence
# d - feature dimension
# s - strategies

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def max_neg_value(t):
    return -torch.finfo(t.dtype).max

# attend function

def attend(q, k, v, mask, gates = None):
    sim = einsum(q, k, 'b h i d, b h j d -> b h i j') * q.shape[-1] ** -0.5

    if exists(gates):
        sim = sim + gates.log() # scales the attention weights: g·exp(q·k), 0 would leave the token out

    sim = sim.masked_fill(~mask, max_neg_value(sim))

    return einsum(sim.softmax(dim = -1), v, 'b h i j, b h j d -> b h i d')

# classes

PATHWAYS = ('cmp', 'slc', 'win') # compressed = Global, selected = Salient, sliding = Local (paper Sec. 3.1)

class SparseAttention(Module):
    def __init__(
        self,
        dim,#总的维度
        dim_head,#一个头的维度
        heads,#头的数量
        sliding_window_size,
        compress_block_size,
        compress_block_sliding_stride,
        selection_block_size,
        num_selected_blocks,
        num_compressed_mem_kv = 1,
        causal = False,
        use_diff_topk = True, # False is for ablation only: ψ and rep(B_j) then get no gradient
        use_triton_kernel = False,
        compress_mlp: Module | None = None,
        compress_mlp_expand_factor = 1.,
        pathways = PATHWAYS, # ablations (Table 6): a subset of PATHWAYS; the gate is renormalised over it
        fixed_gates = False, # ablation: equal weights over the pathways instead of the gate MLPs
        random_selection = False # ablation: pick valid blocks at random instead of by score
    ):
        super().__init__()

        assert set(pathways) <= set(PATHWAYS) and len(pathways) > 0, f'pathways must be a subset of {PATHWAYS}'
        self.pathways = tuple(p for p in PATHWAYS if p in pathways)
        self.fixed_gates = fixed_gates
        self.random_selection = random_selection

        self.heads = heads
        self.dim_head = dim_head

        dim_inner = dim_head * heads

        # autoregressive or not - will extend this work for long context video / genomics use-cases

        self.causal = causal

        # rotary

        self.rotary_emb = RotaryEmbedding(dim_head)

        # qkv

        self.query = nn.Linear(dim, dim_inner)
        self.key = nn.Linear(dim, dim_inner)
        self.value = nn.Linear(dim, dim_inner)

        # sliding window strategy

        self.sliding_window = LocalAttention(
            dim = dim_head,
            window_size = sliding_window_size,
            causal = causal,
            exact_windowsize = True,
            autopad = True,
            use_rotary_pos_emb = False
        )

        self.sliding_window_size = sliding_window_size

        # compress strategy

        self.compress_block_size = compress_block_size  #等同于l，代表一个block的序列长度
        self.compress_block_sliding_stride = compress_block_sliding_stride   #等同于d，代表一个block的滑动步长
        assert self.compress_block_size >= self.compress_block_sliding_stride, 'compress_block_size must be >= compress_block_sliding_stride'
        assert self.compress_block_sliding_stride > 0, 'compress_block_sliding_stride must be greater than 0'
        assert divisible_by(selection_block_size, self.compress_block_sliding_stride), f'selection_block_size {selection_block_size} must be divisible by compress_block_sliding_stride {self.compress_block_sliding_stride}'

        assert num_compressed_mem_kv > 0
        self.num_mem_compress_kv = num_compressed_mem_kv
        self.compress_mem_kv = nn.Parameter(torch.zeros(2, heads, num_compressed_mem_kv, dim_head))
        
        self.k_intrablock_positions = nn.Parameter(torch.zeros(heads, self.compress_block_size, dim_head))
        self.v_intrablock_positions = nn.Parameter(torch.zeros(heads, self.compress_block_size, dim_head))


        if not exists(compress_mlp):
            compress_dim = self.compress_block_size * dim_head
            compress_mlp_dim_hidden = int(compress_mlp_expand_factor * compress_dim)

            compress_mlp = nn.Sequential(
                Rearrange('b h w n d -> b h w (n d)'),
                nn.Linear(compress_dim, compress_mlp_dim_hidden),
                nn.ReLU(),
                nn.Linear(compress_mlp_dim_hidden, dim_head),
            )

        self.k_compress = deepcopy(compress_mlp)
        self.v_compress = deepcopy(compress_mlp)

        # 论文训练感知重要性块选择机制
        # 实现函数 s_j = ψ(q_t, rep(B_j)) 和块表示 rep(B_j)

        self.use_diff_topk = use_diff_topk
        self.selection_block_size = selection_block_size

        assert num_selected_blocks >= 0

        if num_selected_blocks == 0:
            print(f'`num_selected_blocks` should be set greater than 0, unless if you are ablating it for experimental purposes')

        self.num_selected_blocks = num_selected_blocks

        # imported here, so that a missing package stops a run at its start and not at its first evaluation
        self.use_triton_kernel = use_triton_kernel
        if use_triton_kernel:
            try:
                from .triton_native_sparse_attention import native_sparse_attend
            except ImportError as exc:
                raise ImportError(
                    "SparseAttention(use_triton_kernel=True) requires "
                    "triton (tested: 3.1.0). "
                    "Install it or set model.use_triton_kernel=False to use "
                    "the PyTorch fallback."
                ) from exc
            self.native_sparse_attend = native_sparse_attend

        # 论文要求的块表示函数 rep(B_j) - 消融实验显示2层MLP最佳
        self.block_representation_mlp = nn.Sequential(
            nn.Linear(dim_head, dim_head),
            nn.ReLU(),
            nn.Linear(dim_head, dim_head),
            nn.LayerNorm(dim_head)  # 稳定训练
        )

        # 论文要求的重要性分数函数 ψ(q_t, rep(B_j))
        # 可以是点积、双线性映射或小型MLP
        self.importance_score_function = nn.Sequential(
            nn.Linear(dim_head * 2, dim_head),  # 拼接 q_t 和 rep(B_j)
            nn.ReLU(),
            nn.Linear(dim_head, 1),  # 输出标量分数
            nn.Sigmoid()  # 确保分数在[0,1]范围
        )

        # Gumbel-Softmax采样参数
        self.gumbel_temperature = nn.Parameter(torch.tensor(1.0))  # 可学习的温度参数
        # the temperature divides the scores and the Gumbel noise alike, so it never changes which blocks are picked;
        # this scale, applied before the noise, lets training make the pick of the sigmoid scores (in [0, 1]) sharper
        self.score_scale = nn.Parameter(torch.tensor(1.0))

        # 论文门控融合机制：可学习的门控机制 $g_{t}^{c}$ 依赖于当前查询
        # 通过轻量级MLP预测三路径权重，实现动态权衡

        # 为每个头创建独立的门控MLP
        self.gate_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim_head, dim_head // 2),
                nn.ReLU(), 
                nn.Linear(dim_head // 2, 3),
                nn.Softmax(dim=-1)
            ) for _ in range(heads)
        ])

        # split and merging heads

        self.split_heads = Rearrange('b n (h d) -> b h n d', d = dim_head)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        # combining heads

        self.combine_heads = nn.Linear(dim_inner, dim, bias = False)

    def compress_windows(self, num_windows, device):
        # token indices of each compression window, in a sequence padded on the left by the window overlap
        starts = arange(num_windows, device = device) * self.compress_block_sliding_stride
        return starts[:, None] + arange(self.compress_block_size, device = device)

    def compress(self, run, positions, mlp):
        # Equation (7) of the Native Sparse Attention paper for every complete window, plus the tokens later ones still need
        stride = self.compress_block_sliding_stride
        num_windows = (run.shape[-2] - (self.compress_block_size - stride)) // stride
        windows = run[:, :, self.compress_windows(num_windows, run.device)]
        return mlp(windows + positions[:, None]), run[:, :, num_windows * stride:]

    def rotate(self, t, offset):
        # in fp32: positions are built in the input dtype, and fp16 cannot count past 2048
        return self.rotary_emb.rotate_queries_or_keys(t.float(), offset = offset).type(t.dtype)

    def select_blocks(self, q, ck, q_pos, horizon, mask):
        """Top-n complete blocks per query by s_j = ψ(q_t, rep(B_j)): their indices, which are real picks, their gates."""
        size = self.selection_block_size
        windows_per_block = size // self.compress_block_sliding_stride
        num_blocks = ck.shape[-2] // windows_per_block

        # shortcut: holds every (query, window) pair (about 0.3 GB per video for 12 layers and a 20-frame bank in fp16),
        # score the queries in chunks if a longer bank runs out of memory
        reps = self.block_representation_mlp(ck[:, :, :num_blocks * windows_per_block])
        pairs = cat((
            repeat(q, 'b h n d -> b h n w d', w = reps.shape[-2]),
            repeat(reps, 'b h w d -> b h n w d', n = q.shape[-2])
        ), dim = -1)
        scores = reduce(self.importance_score_function(pairs), 'b h n (j w) 1 -> b h n j', 'mean', w = windows_per_block)
        if self.random_selection:
            scores = torch.rand_like(scores)

        # future and all-padding blocks must never be picked, and a query's own block is always attended to anyway
        blocks = arange(num_blocks, device = q.device)
        valid = ((blocks != q_pos // size) & (blocks * size <= horizon)).expand_as(scores)
        if exists(mask):
            valid = valid & mask[:, None, None, :num_blocks * size].unflatten(-1, (num_blocks, size)).any(dim = -1)

        # the extra null slot (logit 0) keeps a gradient when there is a single candidate;
        # -1e4 rather than -inf, whose division by the temperature has a nan gradient
        logits = F.pad((scores.float() * self.score_scale).masked_fill(~valid, -1e4), (1, 0))
        if self.training:
            logits = logits - torch.empty_like(logits).exponential_().log() # Gumbel noise
            probs = (logits / self.gumbel_temperature.clamp(min = 0.1)).softmax(dim = -1)
        else:
            probs = logits.softmax(dim = -1)
        logits, probs = logits[..., 1:], probs[..., 1:]

        # ranked by the logits: with a large scale the softmax rounds every runner-up to the same 0
        indices = logits.masked_fill(~valid, -torch.inf).topk(min(self.num_selected_blocks, num_blocks), dim = -1).indices
        picked, probs = valid.gather(-1, indices), probs.gather(-1, indices)

        # straight-through: exactly 1 forward, the gradient of the soft weights backward
        gates = (1. + (probs - probs.detach())).type(q.dtype) if self.use_diff_topk and probs.requires_grad else None
        return indices, picked, gates

    def forward(
        self,
        inp,
        cache = None,
        context = None,
        mask = None,
        return_cache = False
    ):
        """
        Full, cached and memory-bank calls share this code, so they cannot drift apart.

        inp: b n dim, the tokens to compute outputs for
        cache: what the previous call returned with `return_cache = True`
        context: b m dim, earlier tokens that are only attended to (memory bank)
        mask: b (cached + m + n), True for real tokens
        """
        if exists(cache) and not self.causal:
            raise ValueError('a cache is only valid for causal attention')

        batch, seq_len, device = *inp.shape[:2], inp.device
        overlap_len = self.compress_block_size - self.compress_block_sliding_stride

        tokens = cat((context, inp), dim = 1) if exists(context) else inp
        q, k, v = map(self.split_heads, (self.query(inp), self.key(tokens), self.value(tokens)))

        if exists(cache):
            past_k, past_v, ck, cv, run_k, run_v = cache
        else:
            past_k = past_v = ck = cv = k[:, :, :0]
            run_k = run_v = k.new_zeros(batch, self.heads, overlap_len, self.dim_head)

        past_len = past_k.shape[-2]
        total_len = past_len + k.shape[-2]
        offset = total_len - seq_len

        q_pos = arange(offset, total_len, device = device)[:, None]
        horizon = q_pos if self.causal else torch.full_like(q_pos, total_len) # last position a query may look at

        if exists(mask):
            padding = ~mask[:, None, past_len:, None]
            k, v = k.masked_fill(padding, 0.), v.masked_fill(padding, 0.)

        # compressed key / values, from the unrotated ones https://arxiv.org/abs/2501.18795

        new_ck, run_k = self.compress(cat((run_k, k), dim = -2), self.k_intrablock_positions, self.k_compress)
        new_cv, run_v = self.compress(cat((run_v, v), dim = -2), self.v_intrablock_positions, self.v_compress)
        ck, cv = cat((ck, new_ck), dim = -2), cat((cv, new_cv), dim = -2)

        # 1. coarse attention over compressed: a window is visible once all its tokens are in the past

        num_windows = ck.shape[-2]
        cmask = (arange(num_windows, device = device) + 1) * self.compress_block_sliding_stride <= horizon
        if exists(mask):
            has_token = F.pad(mask, (overlap_len, 0))[:, self.compress_windows(num_windows, device)].any(dim = -1)
            cmask = cmask & has_token[:, None, None]
        cmask = F.pad(cmask, (self.num_mem_compress_kv, 0), value = True)

        outs = {}
        mem_ck, mem_cv = repeat(self.compress_mem_kv, 'kv ... -> kv b ...', b = batch)
        if 'cmp' in self.pathways:
            outs['cmp'] = attend(q, cat((mem_ck, ck), dim = -2), cat((mem_cv, cv), dim = -2), cmask)

        # 2. 论文训练感知重要性块选择路径: the selected blocks plus the query's own block

        if 'slc' in self.pathways:
            indices, picked, gates = self.select_blocks(q, ck, q_pos, horizon, mask)

        q, k = self.rotate(q, offset), self.rotate(k, past_len)
        k, v = cat((past_k, k), dim = -2), cat((past_v, v), dim = -2)

        # the kernel is causal only, and wants at least one selection
        if 'slc' in self.pathways and self.use_triton_kernel and self.causal and indices.shape[-1] > 0:
            outs['slc'] = self.native_sparse_attend(
                q, k, v,
                self.selection_block_size,
                indices.masked_fill(~picked, 0),
                picked,
                gates,
                mask
            )
        elif 'slc' in self.pathways:
            # shortcut: dense similarity to all tokens, gather only the picked blocks once sequences pass about 5000 tokens
            position = arange(total_len, device = device)
            block = position // self.selection_block_size
            per_block = (*indices.shape[:-1], (total_len - 1) // self.selection_block_size + 1)

            fmask = torch.zeros(per_block, dtype = torch.bool, device = device).scatter(-1, indices, picked)[..., block]
            fmask = (fmask | (block == q_pos // self.selection_block_size)) & (position <= horizon)
            if exists(mask):
                fmask = fmask & mask[:, None, None]
            if exists(gates):
                gates = gates.new_ones(per_block).scatter(-1, indices, gates)[..., block]

            outs['slc'] = attend(q, k, v, fmask, gates)

        # 3. 滑动窗口路径: LocalAttention wants as many queries as keys, so blank queries stand in for the earlier tokens

        lead = min(offset, self.sliding_window_size)
        if 'win' in self.pathways:
            outs['win'] = self.sliding_window(
                F.pad(q, (0, 0, lead, 0)),
                k[:, :, offset - lead:],
                v[:, :, offset - lead:],
                mask = mask[:, offset - lead:] if exists(mask) else None
            )[:, :, lead:]

        # 论文门控融合机制：通过可学习的门控机制 $g_{t}^{c}$ 动态权衡三个路径的信息
        # 实现公式：$o_{t}^{*} = \Sigma_{c \in \{cmp, slc, win\}} g_{t}^{c} \text{Attn}(q_{t}, \tilde{K}_{t}^{c}, \tilde{V}_{t}^{c})$

        if self.fixed_gates:
            gate_weights = q.new_full((*q.shape[:-1], len(self.pathways)), 1. / len(self.pathways))
        else:
            gate_weights = stack([mlp(q[:, h]) for h, mlp in enumerate(self.gate_mlps)], dim = 1)
            if len(self.pathways) < len(PATHWAYS):
                gate_weights = gate_weights[..., [PATHWAYS.index(p) for p in self.pathways]]
                gate_weights = gate_weights / gate_weights.sum(dim = -1, keepdim = True)
        pathway_outputs = stack([outs[p] for p in self.pathways])
        out = einsum(gate_weights, pathway_outputs, 'b h n s, s b h n d -> b h n d')

        # merge heads and combine them

        out = self.combine_heads(self.merge_heads(out))

        if not return_cache:
            return out

        # flat and batch-first, as beam search reorders every tensor of a layer's cache on dim 0
        return out, (k, v, ck, cv, run_k, run_v)
