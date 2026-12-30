"""The fine-selection path of SparseAttention on a GPU: the Triton kernel against the PyTorch code, forward + backward.

usage, from the repo root: python repro/triton_benchmark.py [tokens per frame, default 62] [padded text tokens, 10]
A SparseAttention of the Q-Former config (12 heads of 64, 4 blocks of 16) runs one frame in training under fp16
autocast, after t frames of memory bank, to capture the inputs of its fine path; the text of every frame has the same
padding at its end. Both paths then run on those inputs. Times: median of 20 runs after 3, from CUDA events.
Memory: the peak allocated during a run, above what was allocated before it.
"""

import statistics
import sys

import torch

sys.path.insert(0, "code/gpu-67")
from lavis.models.blip2_models import my_nsa  # noqa: E402

frame, padded = (int(a) for a in (sys.argv[1:] + ["62", "10"])[:2])
device = "cuda"
model = my_nsa.SparseAttention(
    dim=768, dim_head=64, heads=12, sliding_window_size=32, compress_block_size=8, compress_block_sliding_stride=8,
    selection_block_size=16, num_selected_blocks=4, causal=True, use_triton_kernel=True,
).to(device).train()


def capture(frames):
    """The inputs of the fine path, for the last of `frames` frames."""
    seen = {}
    select, attend = model.select_blocks, model.native_sparse_attend

    def selected(*args):
        seen["indices"], seen["picked"], seen["gates"] = result = select(*args)
        return result

    def kernel(q, k, v, block_size, indices, fmask, gates, mask):
        seen.update(q=q, k=k, v=v, mask=mask)
        return attend(q, k, v, block_size, indices, fmask, gates, mask)

    model.select_blocks, model.native_sparse_attend = selected, kernel
    x = torch.randn(1, frames * frame, 768, device=device)
    mask = (torch.arange(frame, device=device) < frame - padded).repeat(frames)[None]
    with torch.autocast("cuda", dtype=torch.float16):
        model(x[:, -frame:], context=x[:, :-frame] if frames > 1 else None, mask=mask)
    model.select_blocks, model.native_sparse_attend = select, attend
    return {key: value.detach() for key, value in seen.items()}


def pytorch_path(q, k, v, indices, picked, gates, mask):
    """The else branch of SparseAttention.forward, without a cache."""
    total_len, size = k.shape[-2], model.selection_block_size
    q_pos = torch.arange(total_len - q.shape[-2], total_len, device=device)[:, None]
    position = torch.arange(total_len, device=device)
    block = position // size
    per_block = (*indices.shape[:-1], (total_len - 1) // size + 1)
    fmask = torch.zeros(per_block, dtype=torch.bool, device=device).scatter(-1, indices, picked)[..., block]
    fmask = (fmask | (block == q_pos // size)) & (position <= q_pos) & mask[:, None, None]
    gates = gates.new_ones(per_block).scatter(-1, indices, gates)[..., block]
    return my_nsa.attend(q, k, v, fmask, gates)


def triton_path(q, k, v, indices, picked, gates, mask):
    return model.native_sparse_attend(q, k, v, model.selection_block_size, indices.masked_fill(~picked, 0), picked, gates, mask)


def measure(path, inputs):
    leaves = [inputs[key].clone().requires_grad_() for key in ("q", "k", "v", "gates")]
    args = (*leaves[:3], inputs["indices"], inputs["picked"], leaves[3], inputs["mask"])
    with torch.autocast("cuda", dtype=torch.float16):
        out = path(*args)
    torch.manual_seed(0)
    grad = torch.randn_like(out)  # the same for both paths
    times = {"forward": [], "forward + backward": []}
    for run in range(23):
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, middle, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        with torch.autocast("cuda", dtype=torch.float16):
            out = path(*args)
        middle.record()
        torch.autograd.backward(out, grad)
        end.record()
        end.synchronize()
        peak = (torch.cuda.max_memory_allocated() - before) / 2**20
        if run >= 3:
            times["forward"].append(start.elapsed_time(middle))
            times["forward + backward"].append(start.elapsed_time(end))
        grads = [leaf.grad.float() for leaf in leaves]
        grads[3] = grads[3] * inputs["picked"]  # the gates of blocks not picked are 1 and get no gradient upstream
        for leaf in leaves:
            leaf.grad = None
    return out.float(), grads, {key: statistics.median(value) for key, value in times.items()}, peak


print(f"GPU {torch.cuda.get_device_name()}, {frame} tokens a frame, the last {padded} padded, batch 1")
print("frames | q x k | path | forward ms | fwd+bwd ms | peak MiB | rel. error out, dq, dk, dv, dgates")
for frames in (1, 5, 21):
    inputs = capture(frames)
    shape = f"{inputs['q'].shape[-2]} x {inputs['k'].shape[-2]}"
    results = {name: measure(path, inputs) for name, path in (("PyTorch", pytorch_path), ("Triton", triton_path))}
    reference = results["PyTorch"]
    for name, (out, grads, times, peak) in results.items():
        errors = [((a - b).norm() / b.norm()).item() for a, b in zip([out] + grads, [reference[0]] + reference[1])]
        print(f"{frames} | {shape} | {name} | {times['forward']:.3f} | {times['forward + backward']:.3f} | {peak:.1f} | "
              + ", ".join(f"{e:.1e}" for e in errors), flush=True)
