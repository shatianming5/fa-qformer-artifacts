# 远端环境记录

## 可达性

2026-12-29 检索时：

- `gpu-67`、`gpu-138`、`gpu-68`、`gpu-94` 可通过 SSH 访问；项目副本位于 `gpu-67` 与 `gpu-138`。
- `gpu-134`、`gpu-186`、`gpu.9` connection refused；`gpu-183`、`gdpo-183` publickey denied；`gpu-136`、`gpu-138pro` connection closed。

## 原始环境

- 日志中使用的原始环境为 `/home/zechuan/miniconda3/envs/test1`（Python 3.10 路径见 `code/gpu-67/nohup.out` 第 11 行附近），该环境在 gpu-67 和 gpu-138 均已不存在。
- 未找到该环境的 `pip freeze` / `conda list --explicit` 存档。
- `code/gpu-67/requirements.txt` 为上游未固定大部分版本的依赖列表，包含 `torch>=1.10.0`、`torchvision`、`transformers>=4.28.0`、`timm==0.4.12`、`fairscale==0.4.4`、`webdataset` 等；没有列出 `native_sparse_attention_pytorch` 和 Triton 的固定版本。
- `code/gpu-67/nohup.out` 记录到 `Pytorch pre-release version 2.5.1.post303`，以及 `torchvision` 图像扩展加载警告。

## 现存 conda 环境（gpu-67）

| 环境 | Python | torch | `native_sparse_attention_pytorch` |
|---|---|---|---|
| `ai_scientist` | 3.11.9 | 2.4.0+cu121 | 未安装 |
| `gdpocode` | 3.11.15 | 2.6.0+cu124 | 未安装 |
| `gdpotool` | 3.10.20 | 2.4.0+cu121 | 未安装 |
| `iraod` | 3.10.20 | 2.0.1+cu118 | 未安装 |
| `llada` | 3.11.9 | 2.6.0+cu124 | 未安装 |
| `mmrote2` | 3.10.16 | 2.0.1+cu117 | 未安装 |
| `pllms` | 3.12.16 | 2.13.0+cu130 | 未安装 |
| `time-library` | 3.8.0 | 1.7.1 | 未安装 |
| `tp310` | 3.10.12 | 2.2.1+cu121 | 未安装 |

gpu-138 仅见 `iraod` 环境。gpu-67/138 均未在现存环境中找到 `native_sparse_attention_pytorch`。

## 代码依赖与缺失

- `code/gpu-67/lavis/models/blip2_models/Qformer.py:499-510` 默认以 `use_triton_kernel=True` 构造 `SparseAttention`。
- 原始快照在构造模型时导入外部包 `native_sparse_attention_pytorch` 的 kernel。修复后的代码改为导入随仓库提供的副本 `code/gpu-67/lavis/models/blip2_models/triton_native_sparse_attention.py`（来自 0.2.2 版，见 `docs/fixes.md`“什么时候用 Triton”），只需要 triton。缺少 triton 会直接报错并给出提示；设 `model.use_triton_kernel=False` 则不需要它，全部使用 PyTorch 实现。
- LLM 的 Flash Attention 被强制禁用：`modeling_llama.py:43-46`、`:181`。
- 原始视频、抽帧与 `data/*/preprocessed` 缓存未在代码目录中找到；`code/gpu-67/data/` 仅包含从 git HEAD 恢复的标注文件和 `extract_frames.py`。
- 预处理日志 `code/gpu-67/preprocess.log`、脚本 `code/gpu-67/tools/` 已随快照保存。
