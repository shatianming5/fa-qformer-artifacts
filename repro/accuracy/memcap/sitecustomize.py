# Opt-in GPU memory cap for a shared card: with FAQ_CUDA_MEM_MIB set, the train.py process caps PyTorch's caching
# allocator at that many MiB (torch.cuda.set_per_process_memory_fraction), so cached blocks are freed before the
# process grows past it. Unset: nothing happens. Use via train.sh: PDEPS=<this dir> FAQ_CUDA_MEM_MIB=21500 ...
import os, sys
_mib = os.environ.get("FAQ_CUDA_MEM_MIB")
if _mib and sys.argv and os.path.basename(sys.argv[0]) == "train.py":  # not the torchrun launcher
    import torch
    _total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(int(_mib) * 2**20 / _total, 0)
    print(f"sitecustomize: CUDA allocator capped at {_mib} MiB of {_total >> 20} MiB", flush=True)
