# FA-QFormer 远端材料归档

本仓库是 2026-12-29 对远端 GPU 机器做只读检索后的材料快照，用于保存 FA-QFormer / MA-LMM 相关代码、配置、日志、预测结果与数据位置清单。仓库包含两个远端工作区副本中的非权重文件；**原始 checkpoint 未上传**，按约定保留在远端并以 SHA256 清单登记。

## 重要边界

- 当前代码不是独立仓库，而是对上游 `MA-LMM` 工作树的未提交修改：`gpu-67` 为 2025-06-28 左右的版本（含 Gumbel-Softmax、可学习门控、FrameAware 模块），`gpu-138` 为 2025-05 左右的旧版本。
- 远端未找到 HourVideo、LongVideoBench、EPIC-Kitchens-100 数据或代码，也未找到 SeerAttention / MMInference / Performer / Longformer 基线适配、Table 6–8 的门控权重统计与分类脚本、专用 profiling 输出。
- 原始环境 `test1` 在 gpu-67 和 gpu-138 均已不存在；现存 conda 环境中未检测到 `native_sparse_attention_pytorch`。仓库内没有本地 `@triton.jit` kernel，代码依赖外部包 `native_sparse_attention_pytorch`。
- 原始视频、抽帧结果和预处理缓存不在代码目录中，未包含在本仓库；`gpu-67` 的 `data/` 标注在远端工作树被删除，本仓库中的 `code/gpu-67/data/` 是从该副本的 git `HEAD`（`ffe9fa9e89757e4433012029f19286c3c280ab1d`）恢复的标注文件。
- 本文中任何需要重新运行才能复现的数值、性能与精度结论均标为 `未验证`。

## 目录

| 路径 | 内容 |
|---|---|
| `code/gpu-67/` | gpu-67 的 MA-LMM 工作树快照（不含 `.git` 与 `*.pth`），包含 `my_nsa.py`、`Qformer.py`、`tools/`、`run_scripts/`、配置、日志与结果 JSON；`data/` 标注从 git HEAD 恢复 |
| `code/gpu-138-legacy/` | gpu-138 的旧版 MA-LMM 工作树快照（不含 `.git` 与 `*.pth`），用于对照旧版实现 |
| `provenance/` | gpu-67 相对上游 HEAD 的已跟踪代码修改补丁、来源与哈希说明 |
| `inventory/` | 远端主机、checkpoint 与关键代码文件的 CSV 清单及 SHA256 |
| `docs/findings.md` | 六个争议点与本地代码/文件证据的对应关系 |
| `docs/fixes.md` | 已应用的代码修复、验证结果与仍不可修复的核心问题 |
| `repro/` | CPU fallback 依赖与核心模块 smoke tests |
| `docs/environment.md` | 远端 conda 环境、依赖与缺失项 |
| `docs/provenance.md` | 远端路径、git 信息、快照方法及哈希 |

## 修复状态

2026-12-29 对 `code/gpu-67/` 应用了少量行为保持不变或确定性的修复（跳过被丢弃的 FrameAware/对齐计算、修复 cross-attention mask 与 generate 内存库 mask、暴露 `use_triton_kernel` 开关、补充 CPU 测试），详见 `docs/fixes.md`。核心差距仍在：重要性打分 MLP 在现有训练路径中收不到梯度、FrameAware 在 1408→768 配置下实际不生效、Q-Former query memory bank 被绕过，且 HourVideo/基线/profiling/原始环境缺失；因此仍无法复现论文 Table 2–8，所有未重新验证的数值继续标记为 `未验证`。原始远端快照保留在首次提交 `6b60b38` 的历史中。

## 关键证据速查

| 主题 | 证据路径 |
|---|---|
| Gumbel-Softmax 与块选择 | `code/gpu-67/lavis/models/blip2_models/my_nsa.py:151`、`:834-866` |
| Triton 调用与回退分支 | `code/gpu-67/lavis/models/blip2_models/my_nsa.py:868-890` |
| 三路径门控融合 | `code/gpu-67/lavis/models/blip2_models/my_nsa.py:1025-1044` |
| Q-Former 自注意力替换 | `code/gpu-67/lavis/models/blip2_models/Qformer.py:725-747` |
| 跨注意力与 memory bank | `code/gpu-67/lavis/models/blip2_models/Qformer.py:733`、`blip2.py:521-529` |
| LLM Flash Attention 禁用 | `code/gpu-67/lavis/models/blip2_models/modeling_llama.py:43-46`、`:181` |
| LVU / Breakfast 训练脚本 | `code/gpu-67/run_scripts/lvu/train_optimized.sh`、`run_scripts/breakfast/train_optimized.sh` |
| 预处理脚本 | `code/gpu-67/tools/` |
| checkpoint 清单与 SHA256 | `inventory/checkpoints.csv` |

## 使用提示

本仓库是证据归档，不是可直接开箱运行的完整环境。若要重跑，需要从远端取回原始 checkpoint，准备原始视频/帧数据，并按 `code/gpu-67/requirements.txt` 与历史环境另行安装依赖（原 `test1` 环境无 `pip freeze` 存档，且已删除）。所有重新运行结果在独立复核前均应继续标记为 `未验证`。
