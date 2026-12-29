"""
优化工具函数模块，提供各种训练加速方法。
"""
import os
import logging
import torch
import torch.distributed as dist
from typing import Dict, List, Optional, Tuple, Any, Union

logger = logging.getLogger(__name__)

def setup_fsdp(model, config):
    """
    设置FSDP (Fully Sharded Data Parallel)进行模型并行训练
    
    Args:
        model: 要优化的模型
        config: 配置字典，含FSDP相关参数
    
    Returns:
        使用FSDP包装的模型
    """
    try:
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            MixedPrecision,
            BackwardPrefetch,
            StateDictType,
            FullStateDictConfig,
            ShardingStrategy,
        )
        from torch.distributed.fsdp.wrap import (
            transformer_auto_wrap_policy,
            size_based_auto_wrap_policy,
            enable_wrap,
            wrap,
        )
        
        # 检查是否已初始化分布式环境
        if not dist.is_initialized():
            logger.warning("分布式环境未初始化，无法应用FSDP")
            return model
        
        # 获取FSDP配置
        fsdp_config = config.get("fsdp", {})
        mixed_precision = fsdp_config.get("mixed_precision", True)
        shard_strategy_name = fsdp_config.get("sharding_strategy", "FULL_SHARD")
        cpu_offload = fsdp_config.get("cpu_offload", False)
        backward_prefetch = fsdp_config.get("backward_prefetch", "BACKWARD_PRE")
        
        # 配置混合精度
        mixed_precision_config = None
        if mixed_precision:
            mixed_precision_config = MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )
        
        # 设置分片策略
        sharding_strategy = {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
        }.get(shard_strategy_name, ShardingStrategy.FULL_SHARD)
        
        # 设置backward预取策略
        backward_prefetch_val = {
            "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
            "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
            "NO_PREFETCH": None
        }.get(backward_prefetch, BackwardPrefetch.BACKWARD_PRE)
        
        # 获取自动包装策略
        transformer_cls_names = fsdp_config.get("transformer_cls_names", ["LlamaMLP", "LlamaAttention", "LlamaDecoderLayer", "SelfAttention", "TransformerEncoderLayer"])
        auto_wrap_policy = transformer_auto_wrap_policy(
            transformer_layer_cls=[getattr(torch.nn, n) for n in transformer_cls_names if hasattr(torch.nn, n)]
        )
        
        # 创建FSDP模型
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            mixed_precision=mixed_precision_config,
            sharding_strategy=sharding_strategy,
            device_id=torch.cuda.current_device(),
            limit_all_gathers=True,
            cpu_offload=cpu_offload,
            backward_prefetch=backward_prefetch_val,
        )
        
        logger.info(f"模型已使用FSDP包装，策略: {shard_strategy_name}, 混合精度: {mixed_precision}")
        return model
    
    except ImportError as e:
        logger.warning(f"无法导入FSDP所需模块: {e}")
        return model
    except Exception as e:
        logger.warning(f"设置FSDP时出错: {e}")
        return model


def setup_checkpoint_activation(model, use_checkpoint=False, checkpoint_layers=None):
    """
    设置梯度检查点以节省内存
    
    Args:
        model: 要优化的模型
        use_checkpoint: 是否启用梯度检查点
        checkpoint_layers: 要应用检查点的层数列表
    
    Returns:
        配置了梯度检查点的模型
    """
    if not use_checkpoint:
        return model
    
    # 查找可以应用梯度检查点的模块
    checkpoint_layers = checkpoint_layers or ["LlamaDecoderLayer", "TransformerLayer", "Block"]
    
    def apply_checkpoint(module):
        """递归应用梯度检查点"""
        for name, child in module.named_children():
            if child.__class__.__name__ in checkpoint_layers:
                child.gradient_checkpointing = True
                logger.info(f"启用梯度检查点: {child.__class__.__name__}")
            else:
                apply_checkpoint(child)
    
    apply_checkpoint(model)
    logger.info("已启用梯度检查点")
    return model


def optimize_model(model, config):
    """
    应用多种优化技术到模型
    
    Args:
        model: 要优化的模型
        config: 优化配置
    
    Returns:
        优化后的模型
    """
    # 1. 应用梯度检查点
    use_checkpoint = config.get("use_gradient_checkpointing", False)
    if use_checkpoint:
        model = setup_checkpoint_activation(model, use_checkpoint)
    
    # 2. 应用torch.compile (PyTorch 2.0+)
    use_compile = config.get("use_compile", False)
    if use_compile and hasattr(torch, "compile"):
        try:
            compile_mode = config.get("compile_mode", "reduce-overhead")
            logger.info(f"使用torch.compile优化模型，模式: {compile_mode}")
            model = torch.compile(model, mode=compile_mode)
        except Exception as e:
            logger.warning(f"应用torch.compile失败: {e}")
    
    # 3. 应用量化
    quantization = config.get("quantization", None)
    if quantization:
        try:
            bits = quantization.get("bits", 8)
            if bits == 8:
                logger.info("应用Int8量化")
                from torch.ao.quantization import quantize_dynamic
                model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            elif bits == 4:
                logger.info("应用4位量化")
                # 需要单独安装bitsandbytes库
                import bitsandbytes as bnb
                for name, module in model.named_modules():
                    if isinstance(module, torch.nn.Linear):
                        model._modules[name] = bnb.nn.Linear4bit(
                            module.in_features, 
                            module.out_features,
                            bias=module.bias is not None,
                            compute_dtype=torch.float16
                        )
        except Exception as e:
            logger.warning(f"应用量化失败: {e}")
    
    # 4. 应用FSDP（多GPU并行）
    if config.get("use_fsdp", False) and dist.is_initialized() and dist.get_world_size() > 1:
        model = setup_fsdp(model, config)
    
    return model


def optimize_dataloader(dataloader, config):
    """
    优化数据加载器以提高性能
    
    Args:
        dataloader: 要优化的数据加载器
        config: 优化配置
    
    Returns:
        优化后的数据加载器
    """
    # 目前只返回原始加载器，实际优化已在创建加载器时完成
    return dataloader 