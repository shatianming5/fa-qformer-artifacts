#!/bin/bash

# 设置环境变量以优化性能
export PYTHONOPTIMIZE=1           # 禁用assert以提高性能
export CUDA_LAUNCH_BLOCKING=0     # 异步CUDA操作
export TORCH_DISTRIBUTED_DEBUG=0  # 减少调试信息
export TORCH_SHOW_CPP_STACKTRACES=0
export NCCL_DEBUG=0

# 多GPU训练环境设置
NUM_GPUS=8                       # 使用的GPU数量
MASTER_PORT=29500                # 主端口

# 设置数据路径和配置
CONFIG_PATH="lavis/configs/models/blip2_vicuna_instruct.yaml"  # 模型配置路径
CACHE_DIR="./data_cache"                                        # 数据缓存目录

# 创建缓存目录
mkdir -p $CACHE_DIR

# 基本训练参数
BATCH_SIZE=8                     # 每个GPU的批大小
NUM_WORKERS=8                    # 数据加载工作线程数
GRAD_ACCUM=4                     # 梯度累积步数 (有效批大小 = BATCH_SIZE * GRAD_ACCUM * NUM_GPUS)

echo "=== 启动优化训练 ==="
echo "GPU数量: $NUM_GPUS"
echo "每GPU批大小: $BATCH_SIZE"
echo "梯度累积: $GRAD_ACCUM"
echo "有效批大小: $((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"

# 使用torchrun启动多GPU训练
torchrun --nnodes=1 \
         --nproc_per_node=$NUM_GPUS \
         --master_port=$MASTER_PORT \
         train.py \
         --cfg-path $CONFIG_PATH \
         --batch-size $BATCH_SIZE \
         --num-workers $NUM_WORKERS \
         --grad-accum $GRAD_ACCUM \
         --amp \
         --use-webdataset \
         --persistent-workers \
         --pin-memory \
         --benchmark \
         --prefetch-factor 3 \
         --shuffle-buffer 20000 \
         --cache-dir $CACHE_DIR \
         --sdp-attention \
         --use-fsdp \
         --compile \
         --compile-mode reduce-overhead \
         --gradient-checkpointing \
         --find-unused-parameters

# 减少内存使用的训练命令（适用于较小显存的GPU）
# torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
#          train.py \
#          --cfg-path $CONFIG_PATH \
#          --batch-size 4 \
#          --num-workers 4 \
#          --grad-accum 8 \
#          --amp \
#          --use-webdataset \
#          --pin-memory \
#          --gradient-checkpointing \
#          --cpu-offload \
#          --quantize 8 \
#          --cache-dir $CACHE_DIR

# 单卡训练命令示例
# python train.py \
#      --cfg-path $CONFIG_PATH \
#      --batch-size $BATCH_SIZE \
#      --num-workers $NUM_WORKERS \
#      --grad-accum $GRAD_ACCUM \
#      --amp \
#      --use-webdataset \
#      --persistent-workers \
#      --pin-memory \
#      --benchmark \
#      --sdp-attention \
#      --compile

echo "训练完成！" 