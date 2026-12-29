"""Compare SparseAttention's PyTorch path with the real kernel of native-sparse-attention-pytorch 0.2.2, without a GPU.

Triton's interpreter executes the kernel source on the CPU, which takes a few minutes. Two lines of that file are
dropped: its `is_cuda` assertion, and the `annotations` import, which hides the `tl.constexpr` arguments from the
interpreter. The kernel computes in fp16, hence the tolerance.

usage: python3 repro/triton_kernel_check.py   (packages: see the end of repro/requirements-cpu-test.txt)
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "1"  # read when triton is imported

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/gpu-67/lavis/models/blip2_models"))
import my_nsa

KERNEL = "native_sparse_attention_pytorch.triton_native_sparse_attention"
DROPPED = ("assert all([t.is_cuda for t in (q, k, v)])", "from __future__ import annotations")
TOLERANCE = 2e-3


def load_kernel():
    path = importlib.util.find_spec(KERNEL).origin
    source = Path(path).read_text()
    for line in DROPPED:
        if source.count(line) != 1:
            raise RuntimeError(f"unexpected kernel source, expected once: {line}")
        source = source.replace(line, "pass")
    module = sys.modules[KERNEL] = types.ModuleType(KERNEL)
    exec(compile(source, path, "exec"), vars(module))
    return module


def compare(label, length, padded=0, train=False, heads=2, dim_head=16, block=16, picks=2):
    torch.manual_seed(length)
    options = dict(
        dim=heads * dim_head, dim_head=dim_head, heads=heads, sliding_window_size=8, compress_block_size=8,
        compress_block_sliding_stride=8, selection_block_size=block, num_selected_blocks=picks, causal=True,
        use_diff_topk=False,  # with gates, my_nsa.py never calls the kernel
    )
    triton, plain = (my_nsa.SparseAttention(use_triton_kernel=flag, **options) for flag in (True, False))
    plain.load_state_dict(triton.state_dict())
    x = 2 * torch.randn(2, length, heads * dim_head)
    mask = torch.arange(length) < torch.tensor([[length], [length - padded]])

    results = []
    for model in (triton, plain):
        torch.manual_seed(1)  # the same Gumbel noise
        with torch.set_grad_enabled(train):
            output = model.train(train)(x, mask=mask)[mask]
        if train:
            output.square().sum().backward()
        results.append([output.detach()] + [p.grad for p in model.parameters() if p.grad is not None])
    error = max(((a - b).norm() / b.norm()).item() for a, b in zip(*results, strict=True) if b.any())
    print(f"{label}: largest relative error {error:.1e}", "of the output and all gradients" if train else "of the output", flush=True)
    return error


if __name__ == "__main__":
    kernel, calls = load_kernel(), []
    attend = kernel.native_sparse_attend
    kernel.native_sparse_attend = lambda *args, **kwargs: calls.append(1) or attend(*args, **kwargs)
    errors = [
        compare("17 tokens", 17),
        compare("64 tokens, 13 of them padding", 64, padded=13),
        compare("100 tokens, 4 picks", 100, picks=4),
        compare("70 tokens, blocks of 32", 70, block=32),
        compare("60 tokens, head width 64 and 4 picks as in Qformer.py", 60, dim_head=64, picks=4),
        compare("64 tokens, training without gates", 64, train=True),
    ]
    if len(calls) != len(errors) or max(errors) > TOLERANCE:
        sys.exit("FAILED")
    print("OK")
