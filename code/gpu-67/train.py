"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler
import lavis.tasks as tasks
from lavis.common.config import Config
from lavis.common.dist_utils import get_rank, init_distributed_mode
from lavis.common.logger import setup_logger
from lavis.common.optims import (
    LinearWarmupCosineLRScheduler,
    LinearWarmupStepLRScheduler,
)
from lavis.common.registry import registry
from lavis.common.utils import now

# imports modules for registration
from lavis.datasets.builders import *
from lavis.models import *
from lavis.processors import *
from lavis.runners import *
from lavis.tasks import *

def parse_args():
    parser = argparse.ArgumentParser(description="Training")

    parser.add_argument("--cfg-path", required=True, help="path to configuration file.")
    parser.add_argument(
        "--options",
        nargs="+",
        help="override some settings in the used config, the key-value pair "
        "in xxx=yyy format will be merged into config file (deprecate), "
        "change to --cfg-options instead.",
    )
    # 加速训练的相关参数
    parser.add_argument("--amp", action="store_true", help="使用混合精度训练以加速")
    parser.add_argument("--num-workers", type=int, default=None, help="数据加载的worker数量")
    parser.add_argument("--batch-size", type=int, default=None, help="训练的batch size")
    parser.add_argument("--compile", action="store_true", help="使用torch.compile加速模型")
    parser.add_argument("--grad-accum", type=int, default=None, help="梯度累积步数，增大等效batch size")
    parser.add_argument("--cache-dir", type=str, default=None, help="数据缓存目录，加速数据加载")
    parser.add_argument("--benchmark", action="store_true", help="启用cudnn.benchmark以加速固定尺寸输入的卷积操作")
    parser.add_argument("--cpu-offload", action="store_true", help="启用CPU-GPU之间的模型分层，节省GPU内存")
    
    # 数据加载优化参数
    parser.add_argument("--use-webdataset", action="store_true", help="使用WebDataset格式加载数据")
    parser.add_argument("--prefetch-factor", type=int, default=None, help="数据预加载因子，控制预取数据量")
    parser.add_argument("--pin-memory", action="store_true", help="使用锁页内存加速CPU到GPU的数据传输")
    parser.add_argument("--preprocess-on-gpu", action="store_true", help="在GPU上进行数据预处理")
    parser.add_argument("--persistent-workers", action="store_true", help="保持工作进程活跃，减少重启开销")
    
    # 添加新的优化选项
    parser.add_argument("--use-fsdp", action="store_true", help="使用Fully Sharded Data Parallel进行分布式训练")
    parser.add_argument("--fsdp-strategy", type=str, default="FULL_SHARD", choices=["FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD"], 
                        help="FSDP分片策略")
    parser.add_argument("--gradient-checkpointing", action="store_true", help="使用梯度检查点节省内存")
    parser.add_argument("--find-unused-parameters", action="store_true", help="查找未使用的参数，解决DDP相关问题")
    parser.add_argument("--shuffle-buffer", type=int, default=10000, help="WebDataset洗牌缓冲区大小")
    parser.add_argument("--compile-mode", type=str, default="reduce-overhead", 
                       choices=["default", "reduce-overhead", "max-autotune"],
                       help="torch.compile优化模式")
    parser.add_argument("--quantize", type=int, default=None, choices=[8, 4], 
                       help="量化位数，支持8位或4位量化")
    parser.add_argument("--sdp-attention", action="store_true", 
                       help="使用PyTorch 2.0的Scaled Dot Product Attention实现")
    parser.add_argument("--profile", action="store_true", help="使用PyTorch Profiler分析性能瓶颈")

    args = parser.parse_args()
    # if 'LOCAL_RANK' not in os.environ:
    #     os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def setup_seeds(config):
    seed = config.run_cfg.seed + get_rank()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cudnn.benchmark = False
    cudnn.deterministic = True


def get_runner_class(cfg):
    """
    Get runner class from config. Default to epoch-based runner.
    """
    runner_cls = registry.get_runner_class(cfg.run_cfg.get("runner", "runner_base"))

    return runner_cls


def main():
    # allow auto-dl completes on main process without timeout when using NCCL backend.
    # os.environ["NCCL_BLOCKING_WAIT"] = "1"

    # set before init_distributed_mode() to ensure the same job_id shared across all ranks.
    # job_id = now()

    args = parse_args()
    cfg = Config(args)
    dataset_name = list(cfg.datasets_cfg.keys())[0]
    cfg.datasets_cfg[dataset_name]['num_frames'] = cfg.model_cfg.num_frames

    # 应用命令行参数中的加速选项
    if args.amp:
        cfg.run_cfg.amp = True
    if args.num_workers is not None:
        cfg.run_cfg.num_workers = args.num_workers
    if args.batch_size is not None:
        cfg.run_cfg.batch_size_train = args.batch_size
    if args.grad_accum is not None:
        cfg.run_cfg.accum_grad_iters = args.grad_accum
    if args.cache_dir is not None:
        cfg.run_cfg.cache_dir = args.cache_dir
        # 确保缓存目录存在
        os.makedirs(args.cache_dir, exist_ok=True)
    
    # 应用数据加载优化选项
    if args.use_webdataset:
        cfg.run_cfg.use_webdataset = True
    if args.prefetch_factor is not None:
        cfg.run_cfg.prefetch_factor = args.prefetch_factor
    if args.pin_memory:
        cfg.run_cfg.pin_memory = True
    if args.preprocess_on_gpu:
        cfg.run_cfg.preprocess_on_gpu = True
    if args.persistent_workers:
        cfg.run_cfg.persistent_workers = True
    
    # 应用新增的模型优化选项
    if args.use_fsdp:
        cfg.run_cfg.use_fsdp = True
        cfg.run_cfg.fsdp = {
            "sharding_strategy": args.fsdp_strategy,
            "mixed_precision": cfg.run_cfg.get("amp", False),
            "cpu_offload": args.cpu_offload,
        }
    if args.gradient_checkpointing:
        cfg.run_cfg.use_gradient_checkpointing = True
    if args.find_unused_parameters:
        cfg.run_cfg.find_unused_parameters = True
    else:
        cfg.run_cfg.find_unused_parameters = False
    if args.shuffle_buffer:
        cfg.run_cfg.shuffle_buffer = args.shuffle_buffer
    if args.compile:
        cfg.run_cfg.use_compile = True
        cfg.run_cfg.compile_mode = args.compile_mode
    if args.quantize:
        cfg.run_cfg.quantization = {"bits": args.quantize}
    if args.sdp_attention:
        # 如果Llama模型配置存在，添加sdp_attention选项
        if hasattr(cfg, "model_cfg") and hasattr(cfg.model_cfg, "llama_cfg"):
            cfg.model_cfg.llama_cfg.use_sdp_attention = True
        else:
            # 在LlamaConfig创建时添加
            cfg.run_cfg.use_sdp_attention = True
    
    # 启用cudnn.benchmark可以加速固定尺寸输入的卷积
    if args.benchmark:
        print("启用cudnn.benchmark以优化卷积性能")
        cudnn.benchmark = True
        cudnn.deterministic = False  # benchmark和deterministic不能同时为True

    # “_fixed”：修复后前向已改变（见 docs/fixes.md），换用新目录，避免覆盖或续训修复前的checkpoint
    job_id = '{}/{}_{}_fixed/'.format(dataset_name, cfg.model_cfg.arch, cfg.model_cfg.model_type)
    if cfg.run_cfg.prefix:
        job_id += f'{cfg.run_cfg.prefix}/'

    if 'lvu' in dataset_name:
        job_id += '{}/b{}_e{}_lr{}_wd{}_q{}_h{}_f{}_fb{}'.format(
                        cfg.datasets_cfg[dataset_name]['task'], 
                        cfg.run_cfg.batch_size_train * cfg.run_cfg.accum_grad_iters, 
                        cfg.run_cfg.max_epoch, cfg.run_cfg.init_lr, 
                        cfg.run_cfg.weight_decay, cfg.model_cfg.num_query_token,
                        cfg.datasets_cfg[dataset_name]['history'], 
                        cfg.datasets_cfg[dataset_name]['num_frames'], 
                        cfg.model_cfg.memory_bank_length,
                    )
    elif 'coin' in dataset_name or 'breakfast' in dataset_name:
        job_id += 'b{}_e{}_lr{}_wd{}_q{}_f{}_fb{}'.format(
                        cfg.run_cfg.batch_size_train * cfg.run_cfg.accum_grad_iters, 
                        cfg.run_cfg.max_epoch, cfg.run_cfg.init_lr, 
                        cfg.run_cfg.weight_decay, cfg.model_cfg.num_query_token,
                        cfg.datasets_cfg[dataset_name]['num_frames'], 
                        cfg.model_cfg.memory_bank_length,
                    )
    elif 'msvd' in dataset_name or 'msrvtt' in dataset_name or 'activitynet' in dataset_name or 'youcook' in dataset_name:
        job_id += 'b{}_e{}_lr{}_wd{}_q{}_f{}_fb{}'.format(
                        cfg.run_cfg.batch_size_train * cfg.run_cfg.accum_grad_iters, 
                        cfg.run_cfg.max_epoch, cfg.run_cfg.init_lr, 
                        cfg.run_cfg.weight_decay, cfg.model_cfg.num_query_token,
                        cfg.datasets_cfg[dataset_name]['num_frames'], 
                        cfg.model_cfg.memory_bank_length,
                    )

    # 添加加速选项到训练ID
    if cfg.run_cfg.get("amp", False):
        job_id += "_amp"
    if cfg.run_cfg.get("use_fsdp", False):
        job_id += f"_fsdp-{args.fsdp_strategy.lower()}"
    if cfg.run_cfg.get("use_compile", False):
        job_id += "_compile"
    if cfg.run_cfg.get("use_gradient_checkpointing", False):
        job_id += "_ckpt"
    if cfg.run_cfg.get("use_webdataset", False):
        job_id += "_wds"
    if args.quantize:
        job_id += f"_q{args.quantize}"
    
    cfg.model_cfg.arch += '_malmm'
    if cfg.model_cfg.freeze_vit:
        job_id += '_freezevit'

    init_distributed_mode(cfg.run_cfg)

    setup_seeds(cfg)

    # set after init_distributed_mode() to only log on master.
    cfg.run_cfg.log_dir = os.path.join('lavis', cfg.run_cfg.output_dir, job_id)
    setup_logger(output_dir=os.path.join('lavis', cfg.run_cfg.output_dir, job_id))

    cfg.pretty_print()

    task = tasks.setup_task(cfg)
    datasets = task.build_datasets(cfg)
    model = task.build_model(cfg)
    
    # CPU卸载以节省GPU内存
    if args.cpu_offload and hasattr(model, "cpu_offload"):
        try:
            model.cpu_offload()
            print("启用CPU卸载以节省GPU内存")
        except Exception as e:
            print(f"CPU卸载失败: {e}")
    
    # 如果使用性能分析
    if args.profile and torch.cuda.is_available():
        try:
            from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler, schedule
            
            print("启用PyTorch性能分析器，结果将保存到./logs/profiler")
            os.makedirs("./logs/profiler", exist_ok=True)
            
            # 设置性能分析器
            prof = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
                on_trace_ready=tensorboard_trace_handler("./logs/profiler"),
                record_shapes=True,
                with_stack=True,
                profile_memory=True,
            )
            
            # 开启性能分析器
            prof.start()
            
            # 在runner中保存profiler引用，以便在训练后正确关闭
            model.profiler = prof
        except Exception as e:
            print(f"性能分析器设置失败: {e}")
    
    # 打印加速参数摘要
    print("-" * 50)
    print("训练加速配置:")
    print(f"混合精度训练: {cfg.run_cfg.get('amp', False)}")
    print(f"数据加载workers: {cfg.run_cfg.num_workers}")
    print(f"Batch大小: {cfg.run_cfg.batch_size_train}")
    print(f"梯度累积: {cfg.run_cfg.accum_grad_iters}")
    print(f"有效批大小: {cfg.run_cfg.batch_size_train * cfg.run_cfg.accum_grad_iters}")
    
    # FSDP配置
    if cfg.run_cfg.get("use_fsdp", False):
        print("\nFSDP配置:")
        print(f"分片策略: {cfg.run_cfg.fsdp['sharding_strategy']}")
        print(f"FSDP混合精度: {cfg.run_cfg.fsdp['mixed_precision']}")
        print(f"CPU卸载: {cfg.run_cfg.fsdp['cpu_offload']}")
    
    # 模型优化配置
    print("\n模型优化配置:")
    print(f"梯度检查点: {cfg.run_cfg.get('use_gradient_checkpointing', False)}")
    print(f"torch.compile: {cfg.run_cfg.get('use_compile', False)}")
    if cfg.run_cfg.get('use_compile', False):
        print(f"编译模式: {cfg.run_cfg.get('compile_mode', 'reduce-overhead')}")
    print(f"量化位数: {cfg.run_cfg.get('quantization', {}).get('bits', 'None')}")
    print(f"SDP Attention: {cfg.run_cfg.get('use_sdp_attention', False)}")
    
    # 数据加载优化配置
    print("\n数据加载优化配置:")
    print(f"使用WebDataset: {cfg.run_cfg.get('use_webdataset', False)}")
    if cfg.run_cfg.get('prefetch_factor', None) is not None:
        print(f"预加载因子: {cfg.run_cfg.prefetch_factor}")
    print(f"锁页内存: {cfg.run_cfg.get('pin_memory', False)}")
    print(f"GPU数据预处理: {cfg.run_cfg.get('preprocess_on_gpu', False)}")
    print(f"持久化工作进程: {cfg.run_cfg.get('persistent_workers', False)}")
    if cfg.run_cfg.get('use_webdataset', False):
        print(f"WebDataset洗牌缓冲区: {cfg.run_cfg.get('shuffle_buffer', 10000)}")
    
    if args.cache_dir:
        print(f"数据缓存目录: {args.cache_dir}")
    if args.benchmark:
        print("已启用cudnn.benchmark优化")
    if args.find_unused_parameters:
        print("已启用find_unused_parameters")
    if args.profile:
        print("已启用性能分析")
    print("-" * 50)
    
    print("Evaluate mode-----------------------------------------------------------------")
    print(cfg.run_cfg.evaluate)
    runner = get_runner_class(cfg)(
        cfg=cfg, job_id=job_id, task=task, model=model, datasets=datasets
    )
    # with profile(
    #     activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    #     on_trace_ready=tensorboard_trace_handler('./logs'),
    # ) as prof:
    print("Get Runner-----------------------------------------------------------------")
    print(runner)
    runner.train()
    
    # 如果使用了性能分析器，确保正确停止
    if args.profile and hasattr(model, "profiler"):
        model.profiler.stop()
        print("性能分析完成，结果已保存到./logs/profiler")


if __name__ == "__main__":
    main()
