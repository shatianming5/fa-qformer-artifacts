# Q-Former attention baselines

One config key picks the self-attention of every Q-Former layer: `model.qformer_attn_type`
(`Blip2VicunaInstruct_MALMM(qformer_attn_type=...)`, `init_Qformer(..., qformer_attn_type=...)`).
The default `fa_qformer` builds `my_nsa.SparseAttention` exactly as before, so existing configs behave the same.

| value | class (`lavis/models/blip2_models/qformer_baselines.py`) | source | version | license |
|---|---|---|---|---|
| `fa_qformer` (default) | `my_nsa.SparseAttention` | this repo | - | - |
| `dense` | `DenseAttention` | `Qformer.BertSelfAttention` (LAVIS) | this repo | BSD-3-Clause |
| `performer` | `PerformerAttention` | `performer_pytorch.FastAttention`, github.com/lucidrains/performer-pytorch | pip `performer-pytorch==1.1.4` (repo at fc8b784) | MIT |
| `longformer` | `LongformerAttention` | `transformers.models.longformer.modeling_longformer.LongformerSelfAttention` | `transformers==4.46.3` | Apache-2.0 |
| `seer` | `SeerAttention` | github.com/microsoft/SeerAttention `seer_attn/prefill_sparse` (gate `attn_gate.py`, training `seer_attn/prefill_sparse/llama`) | d7f434b | MIT |
| `mminference` | `MMInferenceAttention` | paper only: Li et al., MMInference, ICML 2025, arXiv:2504.16083 (Alg. 1, App. C); Vertical-Slash from github.com/microsoft/MInference `vertical_and_slash_kernel` | MInference eaa226e | MIT (MInference) |
| upstream MA-LMM | its own tree | github.com/boheumd/MA-LMM | ffe9fa9 | MIT |

Upstream MA-LMM is not a switch value: it is the unchanged upstream tree, run by `repro/bench/efficiency.py --code-dir <clone> --attn upstream`.
`performer-pytorch` (and its import `axial-positional-embedding==0.2.1`) is the only new dependency; install it with
`pip install --no-deps performer-pytorch==1.1.4 axial-positional-embedding==0.2.1`.

## The common interface

Every class takes `forward(inp, cache=None, context=None, mask=None, return_cache=False)`, as `SparseAttention`.
`context` holds the earlier frames of the query memory bank and `mask` is True for the real tokens of `context + inp`.
The memory bank (`blip2.MemoryBank`, the code of the old `MBSparseAttention`, now shared) is applied to every class by
`apply_memory_bank`, with the same length (20), the same detached frames and the same merging of similar frames.
The projections keep BERT's names `query` / `key` / `value`, so the BERT / InstructBLIP weights load into all of them.
None has an output projection: `BertSelfOutput` follows, as for FA-QFormer.
The mask is causal over [bank, frame] for every method but Longformer, as for FA-QFormer (`causal=True`).
The sparse baselines read about the same number of keys per query: 128 (Seer 4 blocks of 32, MMInference budget 128);
FA-QFormer reads 4 x 16 selected + 32 window keys plus all compressed blocks.

## Deviations from the original methods

Dense
- Exactly `BertSelfAttention`, given the bank's keys and values as `past_key_value` and the causal + padding mask as an
  additive -10000 mask.

Performer
- `FastAttention(dim_head, causal=True)` with the package defaults (nb_features = d ln d, softmax kernel, no feature
  redraw during training: the redraw lives in `performer_pytorch.Performer`, which is not used).
- The causal prefix sums need as many queries as keys, so the bank tokens get queries too; their outputs are dropped.
- Padding: the values of padded tokens are zeroed, as `performer_pytorch.SelfAttention` does; their keys stay in the
  normaliser (a property of the package).
- The package divides the key features by their max over all keys and then adds eps = 1e-4. When a later key raises
  that max, the eps lets it move earlier outputs a little (a token far larger than the others moved them by up to 0.53
  in the tests). Without the eps the prefix sums are exactly causal (`test_no_token_sees_the_future`).
- No CUDA causal kernel: the package falls back to its non-CUDA prefix sums when `fast_transformers` is not installed,
  as here; the timings are of that path.
- No cached decoding inside a frame (only the Q-Former LM head would need it, and the video models never call it).

Longformer
- Window 64 (32 keys on each side, as FA-QFormer's sliding window); the input is padded to a multiple of the window.
- Global attention on the first token of every frame (the [CLS] of the question, the text goes before the queries).
- Bidirectional: transformers' implementation has no causal mode.
- The global projections (`query_global` ...) start as copies of the local ones when BERT weights are loaded, as in
  Longformer's conversion from RoBERTa.
- Outputs are computed for the bank tokens too and dropped.

SeerAttention
- Gate `Qavg_Kmaxminavg` of `attn_gate.py`: per block the mean of Q and the max, min and mean of K, a linear layer
  per head for each (hidden size 128, normal init, std 0.02), score = q.k / sqrt(128).
- Block size 32 (the smallest of the official kernels), top-4 blocks per query block, block-causal.
- Training: dense attention, and the gate learns by `KLDivLoss` from the attention map max-pooled per block and
  normalised per row, as the official distillation. The official method trains the gate on a frozen model; here the
  model trains too, so the gate's inputs and its teacher are detached: the gate never changes the attention it learns
  from. The loss of the last frame (the one with a gradient) is added to the model loss (`aux_loss`).
- Inference: the top-k blocks with masked dense attention (SDPA), not the Triton block-sparse kernel: the same output,
  not the same speed.
- Left out: RoPE in the gate (BERT has no RoPE), `last_block_dense` (the current frame is the last block anyway) and
  dense attention for the first quarter of the layers.
- Padded tokens are left out of the gate's pooling.
- At inference the gate pools all queries of a block, so a later query of the same block can change which earlier
  blocks a query reads (as in the original); it never reads a later key.

MMInference
- No public code: aka.ms/MMInference leads to microsoft/MInference, which (at eaa226e, all branches checked) has no
  Grid head or permutation code. So it follows the paper.
- Per head one of three patterns, picked offline by attention recall at the budget: A-shape (first budget/8 keys +
  local), Vertical-Slash (MInference: top verticals and top diagonals of an estimate from the last 64 queries, with the
  first keys and nearest diagonals forced, as `vertical_and_slash_kernel`), Grid (Algorithm 1: per head the stride
  among {frame/2, frame, 2 x frame} whose best phase gets the highest mean attention, then its top phases, plus a local
  window).
- Calibration: the first 20 eval calls (one video, until its bank is full), dense; the picked patterns are stored in
  buffers (`head_pattern`) and saved with the checkpoint.
- Training is dense (MMInference changes inference only).
- Left out: the permutation of Q-boundary / 2D-boundary heads (a reordering for the kernel: under masked dense
  attention it gives the same output) and the modality-boundary handling (the Q-Former sequence has text + queries,
  no image tokens).
- Masked dense attention (SDPA) instead of the sparse kernels: the same output, not the same speed.
- The indices are estimated from all queries of the frame (as MInference's last_q), so a later query can change which
  earlier keys a query reads; it never reads a later key.

## Tests

`repro/tests/test_qformer_baselines.py` (CPU, about 3 s):
`test_output_shape_and_cache`, `test_no_token_sees_the_future`, `test_padding_is_never_attended_to`,
`test_memory_bank_is_the_earlier_part_of_one_sequence`, `test_sparse_heads_cover_dense_at_a_full_budget`,
`test_sparse_inference_drops_keys`, `test_longformer_window_and_global_tokens`,
`test_seer_gate_learns_from_the_attention_map`, `VideoModelTests.test_default_is_fa_qformer`,
`VideoModelTests.test_every_baseline_loads_bert_trains_and_generates`.
