# 六个争议点与当前证据的对应关系

本文件只记录本次远端检索所见到的文件与代码位置，不替论文结论背书。所有未实际重新运行得到的数值均为 `未验证`。

文中描述的是首个提交 `6b60b38` 中的原始快照，行号也指那个版本。代码此后已经修复，现状见 `docs/fixes.md`。

| 编号 | 争议点 | 当前证据 / 代码位置 | 状态 |
|---|---|---|---|
| 1 | Table 6/7 显存与速度“倒挂”；Selected 随 k,l 增大显存下降 | `my_nsa.py:379-387` 有每头三路径门控；`my_nsa.py:1025-1044` 做加权融合；`Qformer.py:451-524` 的 `MemoryProfiler` 未被实例化调用；`train.py:251-338` 仅有可选 `--profile`，未找到 profiling 输出 | 无法从现有文件复现 5.6/8.2 GB、295/185 f/s 或 Table 7 显存序列；`未验证` |
| 2 | Table 2/4/5 显存、速度、OOM 与加速比冲突 | 代码中有三路径实现与门控，但没有 SeerAttention / MMInference / Performer / Longformer 适配，也没有 80GB 卡评测脚本或 pre-fill 计时结果；`modeling_llama.py:43-46,181` 强制关闭 Flash Attention | 5.7× / 7.7×、Performer 135.8 GB、Longformer 142.3 GB 等均未找到来源；`未验证` |
| 3 | HourVideo 53.1% vs Table 5 的 61.8% / 55.4% | 远端未找到 HourVideo 数据集、checkpoint、评测脚本或预测 JSON；现有 checkpoint 仅 LVU `genre` 与 Breakfast | 无法核对 split 或脚本差异；`未验证` |
| 4 | Table 3 七任务均值 66.5% 写成 66.1%；MA-LMM Relation/Speak 数值互换版本对齐 | LVU 代码支持 7 个任务（`code/gpu-67/lavis/projects/malmm/cls_lvu.yaml`、`run_scripts/lvu/`）；结果 JSON 与 `log.txt` 在 `code/gpu-67/lavis/output/lvu_cls/`；未见论文表格生成脚本 | 无法判定当前代码对应 NeurIPS 还是 CVPR 版本；`未验证` |
| 5 | Table 1/4.2 列出但未报告结果的 LongVideoBench、Breakfast、YouCook2、EPIC-Kitchens-100；Table 8 gating 权重统计 | 未见 LongVideoBench、EPIC-Kitchens-100 内容；Breakfast 有训练脚本/日志/旧结果；YouCook2 有 `lavis/projects/malmm/cap_youcook2.yaml`、`run_scripts/youcook2/` 与 git HEAD 标注；未找到 gating 权重统计或分类脚本 | 未报告数据集与 Table 8 统计均无实现/结果证据；`未验证` |
| 6 | Appendix Table 9 的 w=512,l=64,d=32 与 B.2 的 d_v=16,w_v=256 冲突 | `Qformer.py:736-745` 构造 `SparseAttention` 时读取 config，缺省值为 `sliding_window_size=32`、`compress_block_size=8`、`compress_block_sliding_stride=8`、`selection_block_size=16`、`num_selected_blocks=4`；现有 yaml/脚本未发现对这些键的覆盖；`run_scripts/lvu/train_optimized.sh:127-128,166-167` 设置 `memory_bank_length 20`、`num_frames 100` | 代码默认生效值与 Appendix 两处写法均不一致；论文实际表 9 / B.2 配置无法由现有材料确认；`未验证` |

## 关键代码细节

### 1. `SparseAttention` 与 Triton 分支

文件：`code/gpu-67/lavis/models/blip2_models/my_nsa.py`

- `gumbel_softmax_sample`：`:151-179`，自定义 Gumbel 噪声 + softmax + 可选 straight-through。
- 块表示 MLP：`:347-352`；重要性打分 MLP：`:356-361`；`training_soft_selection=True`：`:365`。
- 每头门控 MLP：`:380-387`（`dim_head -> dim_head // 2 -> 3`，Softmax）。
- 训练路径：`:834-861`，Gumbel-Softmax（`hard=False`）后取 top-N；推理路径：`:863-866`，硬 Top-N。
- Triton 分支：`:868-881`，直接 `from native_sparse_attention_pytorch.triton_native_sparse_attention import native_sparse_attend` 并调用；无 `try/except` 自动回退。包不存在时该分支会抛 `ImportError`；只有 `use_triton_kernel` 为假或 `disable_triton_kernel` 为真时才走后面的 flex-attention / PyTorch einsum 分支。
- 注意：仓库内没有自定义 `@triton.jit` kernel；Triton kernel 来自外部包 `native_sparse_attention_pytorch`。

### 2. Q-Former 中的调用与未被替换的注意力

文件：`code/gpu-67/lavis/models/blip2_models/Qformer.py`

- `BertAttention.__init__`：`:725-747`。自注意力使用 `SparseAttention(...)`，默认 `use_triton_kernel=True`（`:736-746`）；跨注意力仍是原生 `BertSelfAttention`（`:733`）。
- `BertAttention.forward`：`:775-823`，自注意力分支在 `:808-812` 调用 `self.self(...)`。
- `apply_memory_bank`（`blip2.py:521-529`）只把 `BertSelfAttention` 实例替换为 `MBBertSelfAttention`，不会替换 `SparseAttention`；`Qformer.bert = apply_memory_bank(...)` 在 `blip2.py:343`。
- `FrameAwareEmbedding`：`Qformer.py:57-190`；`FrameAwareQueryEmbedding`：`:347-386`；`InstructBLIPPretrainedIntegration`：`:192-250`；`VisualTextAlignmentMechanism`：`:251-346`。
- `MemoryProfiler`：`:451-524`，仅定义，未在仓库中发现调用点。

### 3. LLM 注意力

文件：`code/gpu-67/lavis/models/blip2_models/modeling_llama.py`

- `:43-46` 将 `FLASH_ATTENTION_AVAILABLE` 强制设为 `False`；`:181` 将 `self.use_flash_attention = False`，因此 LLM 走标准注意力实现。

### 4. 训练与预处理入口

- `run_scripts/lvu/train_optimized.sh`：`torchrun --nproc_per_node=8`、`cls_lvu.yaml`，覆盖 `num_frames 100`、`memory_bank_length 20`、`freeze_vit True`、`history 100`、`task genre`、`stride 20`、`init_lr 1e-4`、`max_epoch 50`、`seed 42`。
- `run_scripts/breakfast/train_optimized.sh`：类似配置，`task fine`，`num_frames 100`、`memory_bank_length 20`。
- 预处理脚本：`tools/preprocess_breakfast_lvu_style.py`、`tools/run_breakfast_preprocess.py`、`tools/breakfast_config.py`、`tools/breakfast_data_processor.py`、`tools/breakfast_dataset_builder.py`、`tools/breakfast_worker.py`；`preprocess.log` 保存在 `code/gpu-67/`。
- 标注：`code/gpu-67/data/` 来自 git HEAD；LVU/Breakfast 标注 JSON 存在，原始视频/抽帧不在仓库中。

## 现有结果文件的边界

- `code/gpu-67/lavis/output/` 下有 `log.txt`、`config.yaml`、`epoch_detailed_metrics.csv`、`performance_stats.csv` 与 `result/beam5/*.json`；`val_epoch*.json` 包含多个 rank 分片。
- 未找到 TensorBoard event 文件、W&B 记录、独立的 benchmark prediction JSON 汇总脚本、Table 6–8 统计脚本或 HourVideo 结果。
- 部分 LVU 验证集精度可从结果 JSON 与标注计算，但本次未重新运行模型，也未独立复核计算脚本，因此不在此处给出结论性数字；所有此类重算结果均应标记为 `未验证`。

## 补充代码审计发现（2026-12-29 修复时）

以下问题由本地 CPU fallback 测试和代码静态检查确认，详见 `docs/fixes.md`：

| 发现 | 代码位置 | 状态 |
|---|---|---|
| `block_representation_mlp` / `importance_score_function` 没有梯度：默认 `use_diff_topk=False` 时 Gumbel 权重被丢弃；开启后，只有一个候选块时梯度仍为 0，有多个时也只有 1e-07 左右，而且 Triton 0.2.2 要求 `sel_scale` 恒为 1 | `my_nsa.py:232`、`:834-866`；外部包 `native-sparse-attention-pytorch==0.2.2` 的 `NSA.forward` | 已修复，需重训 |
| 选块只屏蔽查询自己所在的块，后面的块仍可被选中，因此会看到未来的 token | `my_nsa.py:808-810` | 已修复，需重训 |
| `FrameAwareEmbedding` 在 1408→768 配置下算完后丢弃结果，返回原输入 | `Qformer.py:183-189` | 已修复，需重训 |
| `apply_memory_bank` 只替换 `BertSelfAttention`；自注意力已是 `SparseAttention`，所以 Q-Former 的 `query_memory_bank` 从未运行 | `blip2.py:48-188`、`:521-529`、`Qformer.py:736-746` | 已修复，需重训 |
| RoPE 的频率全部被设为 1，位置编码每 6.28 个 token 重复一次 | `Qformer.py:1161-1162` | 已修复，需重训 |
| `forward_inference` 用旧版 `csim` 选块和 `to_strategy_combine` 门控，与常规 `forward` 不一致，多头时直接报错 | `my_nsa.py:406-622` | 已修复：删除这条路径，缓存解码与完整前向共用代码 |
| `generate` 传给 cross-attention 的 mask 只有当前帧的长度；`MBBertSelfAttention` 的 cross-attention 忽略 mask | `blip2_vicuna_instruct.py:433`、`blip2.py:134-139` | 已修复（`d4e2d35`） |
| 稀疏自注意力收不到 padding mask | `Qformer.py:808-812` | 已修复 |
| tokenizer 的路径写死为 `/mnt/SSD_4TB/zechuan/bert-base-uncased`，换机器后模型无法构造 | `blip2.py:304` | 已修复 |
