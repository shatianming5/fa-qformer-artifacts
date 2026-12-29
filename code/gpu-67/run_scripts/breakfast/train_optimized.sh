#!/bin/bash

# 优化版 Breakfast 训练脚本 - 使用预处理数据
echo "=== Breakfast 训练优化脚本 - 使用预处理数据 ==="

# 1. 环境变量优化 (与LVU脚本保持一致)
export PYTHONOPTIMIZE=1                   # 禁用assert，提高性能
export CUDA_LAUNCH_BLOCKING=0             # 异步CUDA操作
export TORCH_BACKENDS_CUDNN_BENCHMARK=1   # 启用cudnn benchmark
export TORCH_BACKENDS_CUDNN_DETERMINISTIC=0  # 禁用确定性以获得更好性能
export OMP_NUM_THREADS=16                 # 优化CPU并行
export MKL_NUM_THREADS=16                 # 优化Intel MKL
export NCCL_DEBUG=WARN                    # 减少NCCL调试信息

# 2. 创建优化的数据缓存
echo "创建高速缓存目录..."
mkdir -p ./data_cache_breakfast_optimized

# 3. 检查 Breakfast 预处理数据
PREPROCESSED_DIR="data/breakfast/preprocessed"
if [ -d "$PREPROCESSED_DIR" ] && [ $(ls -1 "$PREPROCESSED_DIR"/*.pt 2>/dev/null | wc -l) -gt 0 ]; then
    echo "找到 Breakfast 预处理数据，将使用优化的数据加载方式"
    USE_PREPROCESSED=true
else
    echo "警告: 未找到 Breakfast 预处理数据，将使用原始数据加载方式"
    USE_PREPROCESSED=false
fi

# 4. GPU配置 (与LVU脚本保持一致)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
NUM_GPUS=8

# 5. Checkpoint配置
RESUME_TRAINING=false                    # 是否从checkpoint继续训练
CHECKPOINT_PATH=""                       # checkpoint文件路径
PRETRAINED_PATH=""                       # 预训练模型路径

# 检查checkpoint路径
DEFAULT_CHECKPOINT_DIR="lavis/output/breakfast_cls/blip2_vicuna_instruct_vicuna7b_fixed/train_breakfast_optimized"

if [ ! -z "$1" ]; then
    # 用户指定了checkpoint路径
    CHECKPOINT_PATH="$1"
    RESUME_TRAINING=true
    echo "用户指定checkpoint路径: $CHECKPOINT_PATH"
else
    # 检查默认checkpoint目录，优先选择latest checkpoint
    if [ -d "$DEFAULT_CHECKPOINT_DIR" ]; then
        # 查找checkpoint_latest.pth文件
        LATEST_CHECKPOINT=$(find "$DEFAULT_CHECKPOINT_DIR" -name "checkpoint_latest.pth" -type f | head -1)
        if [ ! -z "$LATEST_CHECKPOINT" ]; then
            CHECKPOINT_PATH="$LATEST_CHECKPOINT"
            RESUME_TRAINING=true
            echo "找到latest checkpoint: $CHECKPOINT_PATH"
        else
            # 如果没有latest，查找best checkpoint
            BEST_CHECKPOINT=$(find "$DEFAULT_CHECKPOINT_DIR" -name "checkpoint_best.pth" -type f | head -1)
            if [ ! -z "$BEST_CHECKPOINT" ]; then
                CHECKPOINT_PATH="$BEST_CHECKPOINT"
                RESUME_TRAINING=true
                echo "找到best checkpoint: $CHECKPOINT_PATH"
            fi
        fi
    fi
fi

# 验证checkpoint文件
if [ "$RESUME_TRAINING" = true ]; then
    if [ -f "$CHECKPOINT_PATH" ]; then
        echo "将从checkpoint继续训练: $CHECKPOINT_PATH"
        echo "训练将从checkpoint中保存的epoch+1开始（由代码自动处理）"
    else
        echo "错误: checkpoint文件不存在: $CHECKPOINT_PATH"
        exit 1
    fi
else
    echo "未找到checkpoint，将从头开始训练"
fi

# 6. 保持原始训练参数
BATCH_SIZE=1        # 保持原始批大小
NUM_WORKERS=8       # 保持原始worker数量
GRAD_ACCUM=1        # 保持原始梯度累积
PREFETCH_FACTOR=2   # 保持原始预取因子

if [ "$USE_PREPROCESSED" = true ]; then
    echo "使用预处理数据，保持原始训练配置"
else
    echo "使用原始数据加载方式"
fi

echo "训练配置:"
echo "  GPU数量: $NUM_GPUS"
echo "  批大小: $BATCH_SIZE"
echo "  梯度累积: $GRAD_ACCUM"
echo "  有效批大小: $((BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"
echo "  数据加载worker: $NUM_WORKERS"
echo "  继续训练: $RESUME_TRAINING"
if [ "$RESUME_TRAINING" = true ]; then
    echo "  Checkpoint路径: $CHECKPOINT_PATH"
    echo "  起始epoch: 由checkpoint自动确定"
fi

# 6. 启动优化训练
if [ "$RESUME_TRAINING" = true ]; then
    # 从checkpoint继续训练
    torchrun --nproc_per_node=$NUM_GPUS \
        --master_port=34655 \
        train.py \
        --cfg-path lavis/projects/malmm/cls_breakfast.yaml \
        --cache-dir ./data_cache_breakfast_optimized \
        --use-webdataset \
        --shuffle-buffer 50000 \
        --persistent-workers \
        --pin-memory \
        --prefetch-factor $PREFETCH_FACTOR \
        --amp \
        --benchmark \
        --options \
        model.arch blip2_vicuna_instruct \
        model.model_type vicuna7b \
        model.load_finetuned False \
        model.load_pretrained True \
        model.num_query_token 32 \
        model.vit_precision fp16 \
        model.freeze_vit True \
        model.memory_bank_length 20 \
        model.num_frames 100 \
        datasets.breakfast_cls.history 100 \
        datasets.breakfast_cls.task fine \
        datasets.breakfast_cls.stride 20 \
        run.init_lr 1e-4 \
        run.max_epoch 50 \
        run.num_beams 5 \
        run.batch_size_train $BATCH_SIZE \
        run.batch_size_eval $BATCH_SIZE \
        run.accum_grad_iters $GRAD_ACCUM \
        run.num_workers $NUM_WORKERS \
        run.seed 42 \
        run.evaluate False \
        run.report_metric True \
        run.prefix train_breakfast_optimized \
        run.resume_ckpt_path $CHECKPOINT_PATH
else
    # 从头开始训练
    torchrun --nproc_per_node=$NUM_GPUS \
        --master_port=34655 \
        train.py \
        --cfg-path lavis/projects/malmm/cls_breakfast.yaml \
        --cache-dir ./data_cache_breakfast_optimized \
        --use-webdataset \
        --shuffle-buffer 50000 \
        --persistent-workers \
        --pin-memory \
        --prefetch-factor $PREFETCH_FACTOR \
        --amp \
        --benchmark \
        --options \
        model.arch blip2_vicuna_instruct \
        model.model_type vicuna7b \
        model.load_finetuned False \
        model.load_pretrained True \
        model.num_query_token 32 \
        model.vit_precision fp16 \
        model.freeze_vit True \
        model.memory_bank_length 20 \
        model.num_frames 100 \
        datasets.breakfast_cls.history 100 \
        datasets.breakfast_cls.task fine \
        datasets.breakfast_cls.stride 20 \
        run.init_lr 1e-4 \
        run.max_epoch 50 \
        run.num_beams 5 \
        run.batch_size_train $BATCH_SIZE \
        run.batch_size_eval $BATCH_SIZE \
        run.accum_grad_iters $GRAD_ACCUM \
        run.num_workers $NUM_WORKERS \
        run.seed 42 \
        run.evaluate False \
        run.report_metric True \
        run.prefix train_breakfast_optimized
fi

echo "Breakfast 优化训练完成！"

# 7. 训练完成后清理
echo "清理临时文件..."
rm -rf ./data_cache_breakfast_optimized 