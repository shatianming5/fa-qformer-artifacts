"""Time and memory of smoke-training steps, split into ViT, Q-Former (with its sparse attention) and LLM.

usage: as repro/smoke/smoke.sh, with this file in front of train.py, e.g.
    torchrun --nproc_per_node=1 /path/to/repro/smoke/profile_step.py train.py --cfg-path ... --options ...
PROFILE_STEPS (default 6) steps run; the first 2 are left out (Triton compiles then). The medians are printed, then the
process exits without saving anything. Every part is timed between two torch.cuda.synchronize(), which slows the step
a little. The backward of the Q-Former is the whole backward minus that of the LLM, so it includes llm_proj and other
small parts. Memory: the peak allocated while a part runs.
"""

import collections
import os
import runpy
import statistics
import sys
import time

import torch

STEPS, WARMUP = int(os.environ.get("PROFILE_STEPS", 6)), 2
GiB = 2**30
steps, step, shapes = [], collections.defaultdict(float), collections.Counter()


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def timed_forward(module, name, reset_peak):
    def pre(module, args, kwargs):
        module._profile = now()
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()

    def post(module, args, kwargs, output):
        step[name + " forward s"] += now() - module._profile
        if reset_peak:
            step[name + " forward peak GiB"] = max(step[name + " forward peak GiB"], torch.cuda.max_memory_allocated() / GiB)

    module.register_forward_pre_hook(pre, with_kwargs=True)
    module.register_forward_hook(post, with_kwargs=True)


def timed_sparse_backward(module):
    """From the gradient of the output to the gradient of the input."""

    def pre(module, args, kwargs):
        if args[0].requires_grad:
            args[0].register_hook(lambda grad: step.__setitem__("sparse attention backward s", step["sparse attention backward s"] + now() - module._backward))

    def post(module, args, kwargs, output):
        output = output[0] if isinstance(output, tuple) else output
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(module, "_backward", now()))

    module.register_forward_pre_hook(pre, with_kwargs=True)
    module.register_forward_hook(post, with_kwargs=True)


def counted_kernel(attend):
    def call(q, k, v, block_size, indices, fmask, gates=None, kv_mask=None):
        step["kernel calls"] += 1
        shapes[f"q {tuple(q.shape)}, k {tuple(k.shape)}, mask {kv_mask is not None and not kv_mask.all().item()}"] += 1
        step["kernel calls with a query offset"] += k.shape[-2] > q.shape[-2]
        step["kernel calls with gates"] += gates is not None
        step["kernel calls with a key mask"] += kv_mask is not None
        return attend(q, k, v, block_size, indices, fmask, gates, kv_mask)

    return call


def install(model):
    from lavis.models.blip2_models.my_nsa import SparseAttention

    timed_forward(model.visual_encoder, "ViT", True)
    timed_forward(model.Qformer.bert, "Q-Former", True)
    timed_forward(model.llm_model, "LLM", True)

    def llm_inputs(module, args, kwargs):
        embeds = kwargs.get("inputs_embeds")
        if embeds is not None and embeds.requires_grad:
            embeds.register_hook(lambda grad: step.__setitem__("LLM backward s", now() - step["backward start"]))

    model.llm_model.register_forward_pre_hook(llm_inputs, with_kwargs=True)
    for layer in model.Qformer.modules():
        if isinstance(layer, SparseAttention):
            timed_forward(layer, "sparse attention", False)
            timed_sparse_backward(layer)
            if layer.use_triton_kernel:
                layer.native_sparse_attend = counted_kernel(layer.native_sparse_attend)


def report():
    rows = steps[WARMUP:]
    print(f"\n== profile: medians of steps {WARMUP}..{len(steps) - 1}, GPU {torch.cuda.get_device_name()}", flush=True)
    for key in rows[0]:
        if key != "backward start":
            print(f"{key:40s} {statistics.median(r[key] for r in rows):10.3f}", flush=True)
    print("kernel calls by shape, all steps:", dict(shapes), flush=True)


sys.path.insert(0, os.getcwd())  # code/gpu-67, as for train.py
from lavis.tasks.base_task import BaseTask  # noqa: E402

train_step, backward = BaseTask.train_step, torch.Tensor.backward


def profiled_train_step(self, model, samples):
    global step
    if not steps and not step:
        install(model.module if hasattr(model, "module") else model)
    if step:
        steps.append(step)
        if len(steps) == STEPS:
            report()
            os._exit(0)
        step = collections.defaultdict(float)
    start = now()
    torch.cuda.reset_peak_memory_stats()
    result = train_step(self, model, samples)
    step["forward s"] = now() - start
    return result


def profiled_backward(tensor, *args, **kwargs):
    step["backward start"] = start = now()
    torch.cuda.reset_peak_memory_stats()
    backward(tensor, *args, **kwargs)
    step["backward s"] = now() - start
    step["Q-Former and the rest backward s"] = step["backward s"] - step["LLM backward s"]
    step["backward peak GiB"] = torch.cuda.max_memory_allocated() / GiB


BaseTask.train_step, torch.Tensor.backward = profiled_train_step, profiled_backward
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
