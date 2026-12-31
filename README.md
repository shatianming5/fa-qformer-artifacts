# FA-QFormer 远端材料归档

本仓库是 2026-12-29 对远端 GPU 机器做只读检索后的材料快照，用于保存 FA-QFormer / MA-LMM 相关代码、配置、日志、预测结果与数据位置清单。仓库包含两个远端工作区副本中的非权重文件；**原始 checkpoint 未上传**，按约定保留在远端并以 SHA256 清单登记。

## 重要边界

- 当前代码不是独立仓库，而是对上游 `MA-LMM` 工作树的未提交修改：`gpu-67` 为 2025-06-28 左右的版本（含 Gumbel-Softmax、可学习门控、FrameAware 模块），`gpu-138` 为 2025-05 左右的旧版本。
- 远端未找到 HourVideo、LongVideoBench、EPIC-Kitchens-100 数据或代码，也未找到 SeerAttention / MMInference / Performer / Longformer 基线适配、Table 6–8 的门控权重统计与分类脚本、专用 profiling 输出。
- 原始环境 `test1` 在 gpu-67 和 gpu-138 均已不存在；现存 conda 环境中未检测到 `native_sparse_attention_pytorch`。原始快照里没有本地 `@triton.jit` kernel，代码依赖外部包 `native_sparse_attention_pytorch`；修复后的代码自带该 kernel 的副本（见 `docs/fixes.md`）。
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
| `docs/fixes.md` | 已修复的代码问题、验证结果、旧 checkpoint 的处理，以及仍未解决的问题 |
| `repro/` | CPU 单元测试（含 Triton kernel 与 PyTorch 路径的对照）、Triton 基准、冒烟训练和选块小任务的脚本，以及依赖列表 |
| `docs/environment.md` | 远端 conda 环境、依赖与缺失项 |
| `docs/provenance.md` | 远端路径、git 信息、快照方法及哈希 |
| `docs/baselines.md` | Q-Former 注意力基线（`qformer_attn_type`）的来源、改动和测试 |
| `docs/baseline_sources.md` | 论文中各基线数字的出处（自跑、引用或未知） |
| `docs/efficiency.md` | 1k / 10k / 32k 帧的效率实测、加速比、Video-LLaMA 和基线精度的说明 |

## 修复状态

2026-12-29 分两次修复了 `code/gpu-67/`。现在给块打分的 MLP 能收到梯度，选块不会选中未来的 token，FrameAware 和 Q-Former 的 query memory bank 真正参与计算，带缓存的解码与完整前向一致，未接线的模块已删除。随后按作者的决定把 Q-Former 的问题文本放到查询之前（查询现在能读到当前帧的问题），并给选块打分加了可学习的缩放系数。这些改动都有 CPU 测试；GPU 上只做过几百步的冒烟训练（`docs/smoke_run.md`），不是论文复现。

前向计算已经改变，旧 checkpoint 不能沿用，需要重训。HourVideo、基线、profiling 输出和原始环境仍然缺失，所以论文 Table 2–8 仍无法复现，所有未重新验证的数值继续标为 `未验证`。详情见 `docs/fixes.md`；原始远端快照保留在首个提交 `6b60b38` 中。

## 关键证据速查

表中的行号指原始快照 `6b60b38`；修复后的位置见 `docs/fixes.md`。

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

本仓库是证据归档，不是可直接开箱运行的完整环境。评测旧 checkpoint 要用 `6b60b38` 的代码，并从远端取回 checkpoint；使用修复后的代码则要重训。两种情况都需要准备原始视频/帧数据，并按 `code/gpu-67/requirements.txt` 与历史环境另行安装依赖（原 `test1` 环境无 `pip freeze` 存档，且已删除）。所有重新运行结果在独立复核前均应继续标记为 `未验证`。
