# 来源与快照说明

## 远端来源

| 主机 | 项目路径 | git remote | git HEAD | 备份特征 |
|---|---|---|---|---|
| `gpu-67` | `/mnt/SSD2_8TB/zechuan/working/MA-LMM` | `https://github.com/boheumd/MA-LMM.git` | `ffe9fa9e89757e4433012029f19286c3c280ab1d` | 2025-06-28 左右的工作树，含 `my_nsa.py` 的 Gumbel-Softmax 与门控、`Qformer.py` 的 FrameAware 模块；未提交修改 73 项（`git status --porcelain`） |
| `gpu-138` | `/mnt/HDD_14TB/zechuan/MA_LLM/MA-LMM` | `https://github.com/boheumd/MA-LMM.git` | `ffe9fa9e89757e4433012029f19286c3c280ab1d` | 2025-05 左右的旧版本；`my_nsa.py` 与 `Qformer.py` 为旧哈希，未发现 Gumbel/gate/FrameAware 字样 |

原始日志 `/home/zechuan` 的软链接分别指向：

- gpu-67：`/mnt/SSD2_8TB/zechuan`
- gpu-138：`/mnt/HDD_14TB/zechuan`

历史路径 `/mnt/SSD_4TB/zechuan/MA_LLM/MA-LMM` 在检索时已不存在。

## 归档规则

1. 对 gpu-67 与 gpu-138 的工作树做 tar 快照，排除 `.git`、`*.pth`、`__pycache__`、`*.pyc`。
2. gpu-67 的 `data/` 在远端工作树被删除（上游仓库跟踪的标注文件）。本仓库另外通过 `git archive HEAD data` 从该副本的 git HEAD 恢复 `code/gpu-67/data/`；这些文件不是远端工作树当前文件，恢复来源已在提交说明和本文件中注明。
3. `provenance/gpu-67-tracked-modifications.patch` 为 gpu-67 工作树相对 git HEAD 的已跟踪修改 diff，排除 `data/`、`demo.ipynb`、`example/video.mp4` 这类被删除的资源文件。
4. 未修改任何远端文件；所有远端操作均为只读。
5. 2026-12-29 的两次修复提交修改了 `code/gpu-67/` 中的 5 个 Python 文件和 3 个训练脚本；`inventory/key_files.csv` 保留的是远端原始哈希，修复后哈希见 `inventory/patched_key_files.csv`，原始版本可从首个提交 `6b60b38` 查看。

## 关键文件哈希

见 `inventory/key_files.csv`。摘要：

| 文件 | md5 | sha256 |
|---|---|---|
| gpu-67 `my_nsa.py` | `cc0efb2be14937cc80b26781df0bd593` | `7ff6ec61107e86779dc279f185cb7b161b959081be024582cb252a3f49b8c4c4` |
| gpu-67 `Qformer.py` | `6dbd8220d32ca54b25d829442afeb6a5` | `9a372495102579baa9a34d9e5ce7ac20a05abd3df992dac62d16730b01f9c24c` |
| gpu-67 `Qformer_old.py` | `399ae383835e39ea855c673e81e92ea4` | 未计算 |
| gpu-138 `my_nsa.py` | `f68b07f55267f434f7f01f47f1cdc55f` | `86d3a11df33d3f951f1516fbc790adbe8caa3a8b960ac2b9fab003e78d6b8031` |
| gpu-138 `Qformer.py` | `cb431a37dfa890b6d54aed90530568d7` | `0f73baa9d1f5ff7a4956f9381dec421e767f8ce09c198e1011c6450395058538` |

## Checkpoint

4 个 gpu-67 checkpoint（各 2,564,248,372 或 2,564,257,416 bytes）与 2 个 gpu-138 旧版 checkpoint（3,611,408,810 或 3,611,412,928 bytes）按用户选择不放入 GitHub 仓库；绝对路径、时间与 SHA256 见 `inventory/checkpoints.csv`。在 gpu-67 上用 CPU 方式加载 LVU checkpoint 可看到 state dict 含 `gate_mlps`（576 个匹配键）、`block_representation_mlp`（72）、`importance_score_function`（48）、`frame_aware`（22）；该检查记录于 2026-12-29 的检索过程，未在本次仓库整理中重复运行。
