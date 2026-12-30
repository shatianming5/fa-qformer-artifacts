"""The kernel tests of test_sparse_attention.py, with the vendored kernel run in fp32 by Triton's interpreter on the CPU.

usage, from the repo root: python3 repro/tests/kernel_fp32_check.py -v
The kernel casts q, k, v and the output gradient to fp16; with those four casts made fp32 instead (in memory, the file
is not changed), rounding no longer hides a small error, and the tests must hold to 1e-4 instead of their fp16
tolerance. On a GPU tl.dot would round fp32 to tf32, hence the interpreter.
"""

import importlib
import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_sparse_attention as tests  # noqa: E402

kernel = importlib.import_module(tests.KERNEL_MODULE)
source = Path(kernel.__file__).read_text()
for old, new in (
    ('assert q.dtype in [torch.float16, torch.bfloat16], "Only support fp16 and bf16"', "pass"),
    ("t.half() for t in (fq, fk, fv)", "t.float() for t in (fq, fk, fv)"),
    ("do = do.half()", "do = do.float()"),
    ("do_slide = do_slide.half()", "do_slide = do_slide.float()"),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
exec(compile(source, kernel.__file__, "exec"), vars(kernel))  # SparseAttention imports it when built

tests.TritonKernelTests.TOLERANCE = 1e-4
unittest.main(module=tests, defaultTest="TritonKernelTests")
