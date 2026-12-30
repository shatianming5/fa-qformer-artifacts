"""Inference efficiency of the Q-Former attention variants on one long video (docs/efficiency.md).

usage (one method per process, rows are appended to the CSV):
    python repro/bench/efficiency.py --code-dir code/gpu-67 --attn fa_qformer --llm /path/vicuna-7b-v1.1 \
        --frames 1000 10000 32000 --csv repro/bench/results/efficiency_a100.csv
    python repro/bench/efficiency.py --code-dir /path/upstream/MA-LMM --attn upstream ...   # boheumd/MA-LMM

What one row measures, for a batch of 1 video of T random 224x224 frames already on the GPU (fp32, as the data loader
gives it): `model.generate(num_beams=1, max_length=1)`, i.e. ViT + Q-Former (with its memory banks of 20 frames) for
every frame, then the LLM prefill and one token. No outer autocast: the eval path of the code (ViT and LLM run under the
model's own fp16 autocast, the Q-Former in fp32).
- time: wall clock between torch.cuda.synchronize() calls, median of --repeat runs after one warm-up video
  of --warmup-frames (Triton compiles then). Q-Former and attention time come from CUDA events around every
  Qformer.bert call and every Q-Former self-attention call (layer.attention.self), in the same runs.
- peak memory: torch.cuda.max_memory_allocated() over the run, the input video included (its size is a column).
- FLOPs (--flops): torch.utils.flop_counter.FlopCounterMode over one more run; it counts the ops it has formulas
  for (matmul, bmm, baddbmm, conv, SDPA), so elementwise ops, softmax, top-k and the like are not counted, and
  masked-dense code counts as dense. Triton kernels are invisible to it, so FA-QFormer is counted on its PyTorch
  path (use_triton_kernel=False), which computes the same math.
- params: of the model without image_pe (max_num_frames x 1408, it grows with T and is the same for every method).
A run that runs out of memory gives a row with status OOM and the GPU's memory size.
"""

import argparse
import csv
import inspect
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

PROMPT = "What is the person doing in the video?"


def git_sha(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build(args, max_frames):
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    from lavis.models.blip2_models.blip2_vicuna_instruct import Blip2VicunaInstruct_MALMM

    kwargs = dict(llm_model=args.llm, memory_bank_length=20, max_num_frames=max_frames, num_query_token=32,
                  vit_precision="fp16", freeze_vit=True, max_txt_len=30)
    accepted = inspect.signature(Blip2VicunaInstruct_MALMM.__init__).parameters
    if args.attn != "upstream":
        kwargs.update(qformer_attn_type=args.attn, use_triton_kernel=args.attn == "fa_qformer")
    assert all(k in accepted for k in kwargs), f"{args.code_dir} does not take {set(kwargs) - set(accepted)}"
    model = Blip2VicunaInstruct_MALMM(**kwargs).cuda().eval()
    if args.attn == "upstream":
        # upstream passes max_length, which transformers 4.46 counts with the input embeddings; ours passes
        # max_new_tokens: both generate the one token here
        generate = model.llm_model.generate
        model.llm_model.generate = lambda *a, max_length=None, **kw: generate(*a, max_new_tokens=1, **kw)
    return model


class Timers:
    """CUDA events around the calls of some modules, summed per name without a sync per call."""

    def __init__(self, modules):
        self.events = {name: [] for name in modules}
        for name, group in modules.items():
            for module in group:
                module.register_forward_pre_hook(lambda m, a, name=name: self.events[name].append([self.record()]))
                module.register_forward_hook(lambda m, a, o, name=name: self.events[name][-1].append(self.record()))

    @staticmethod
    def record():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def reset(self):
        for name in self.events:
            self.events[name] = []

    def seconds(self):
        torch.cuda.synchronize()
        return {name: sum(a.elapsed_time(b) for a, b in pairs) / 1e3 for name, pairs in self.events.items()}


def run(model, video):
    model.generate({"image": video, "prompt": [PROMPT]}, num_beams=1, max_length=1, min_length=1)


def measure(args, model, timers, frames):
    gpu_mib = torch.cuda.get_device_properties(0).total_memory // 2**20
    row = {"frames": frames, "status": "ok", "gpu_total_MiB": gpu_mib}
    try:
        torch.cuda.empty_cache()
        video = torch.randn(1, 3, frames, 224, 224, device="cuda")
        row["input_MiB"] = round(video.numel() * video.element_size() / 2**20)
        times, parts = [], []
        for _ in range(args.repeat):
            torch.cuda.reset_peak_memory_stats()
            timers.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                run(model, video)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
            parts.append(timers.seconds())
            row["peak_MiB"] = max(row.get("peak_MiB", 0), round(torch.cuda.max_memory_allocated() / 2**20))
        row["full_s"] = statistics.median(times)
        for name in parts[0]:
            row[f"{name}_s"] = statistics.median(p[name] for p in parts)
        row["ms_per_frame"] = 1e3 * row["full_s"] / frames
        row["frames_per_s"] = frames / row["full_s"]
        row["runs"] = len(times)
        if args.flops:
            row.update(count_flops(model, video))
        del video
    except torch.cuda.OutOfMemoryError:
        row.update(status=f"OOM ({gpu_mib} MiB GPU)")
        torch.cuda.empty_cache()
    return row


def count_flops(model, video):
    from torch.utils.flop_counter import FlopCounterMode

    pytorch_path = [m for m in model.modules() if hasattr(m, "use_triton_kernel")]
    for m in pytorch_path:
        m.use_triton_kernel = False
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        run(model, video)
    for m in pytorch_path:
        m.use_triton_kernel = True
    counts = {name: sum(per_op.values()) for name, per_op in counter.get_flop_counts().items()}
    # the counter names modules from the first one called: Qformer.bert (generate is not a forward of the model)
    bert = type(model.Qformer.bert).__name__
    attention = sum(v for k, v in counts.items() if k.startswith(f"{bert}.encoder.layer.") and k.endswith(".attention.self"))
    return {"flops_full_G": counts["Global"] / 1e9, "flops_qformer_G": counts.get(bert, 0) / 1e9,
            "flops_attention_G": attention / 1e9}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-dir", required=True, help="the tree with lavis/ (this repo's code/gpu-67 or upstream MA-LMM)")
    parser.add_argument("--attn", required=True, help="qformer_attn_type, or 'upstream' for upstream MA-LMM")
    parser.add_argument("--label", help="row label, default --attn")
    parser.add_argument("--llm", required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[1000])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--flops", action="store_true")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--repo-sha", help="this repo's commit, when the copy has no .git (default: git rev-parse)")
    args = parser.parse_args()

    torch.manual_seed(0)
    model = build(args, max(args.frames))
    qformer = model.Qformer
    attention = [layer.attention.self for layer in qformer.bert.encoder.layer]
    timers = Timers({"vit": [model.visual_encoder], "qformer": [qformer.bert], "attention": attention, "llm": [model.llm_model]})
    params = sum(p.numel() for name, p in model.named_parameters() if not name.startswith("image_pe."))
    info = {
        "method": args.label or args.attn,
        "params_M": params / 1e6,
        "params_qformer_M": sum(p.numel() for p in qformer.parameters()) / 1e6,
        "params_attention_M": sum(p.numel() for m in attention for p in m.parameters()) / 1e6,
        "gpu": torch.cuda.get_device_name(0),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i",
                                           os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], text=True).strip(),
        "torch": torch.__version__,
        "host": platform.node(),
        "code_sha": args.repo_sha if args.repo_sha and args.attn != "upstream" else git_sha(args.code_dir),
        "bench_sha": args.repo_sha or git_sha(Path(__file__).parent),
        "command": shlex.join([sys.executable, *sys.argv]),
    }

    with torch.no_grad():
        run(model, torch.randn(1, 3, args.warmup_frames, 224, 224, device="cuda"))
    path = Path(args.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    for frames in args.frames:
        row = {**info, **measure(args, model, timers, frames)}
        print(row, flush=True)
        new = not path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(row)


FIELDS = ["method", "frames", "status", "params_M", "params_qformer_M", "params_attention_M", "flops_full_G",
          "flops_qformer_G", "flops_attention_G", "peak_MiB", "input_MiB", "gpu_total_MiB", "full_s", "vit_s",
          "qformer_s", "attention_s", "llm_s", "ms_per_frame", "frames_per_s", "runs", "gpu", "driver", "torch",
          "host", "code_sha", "bench_sha", "command"]

if __name__ == "__main__":
    main()
