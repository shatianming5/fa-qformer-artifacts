# 基线数字的出处

本仓库没有论文源文件，所以不能逐表逐列列出论文里的每个数字。下表按 checklist（`/home/ubuntu/reports/fa-qformer/checklist_report.html`）的 2.1、2.2、5.2 行列出论文中的基线，写明每个数字现在的出处。

- 「自跑」：本仓库有代码、命令和日志，路径写在表里。
- 「引用」：数字来自别的论文，需要写明引用。
- 「未知」：论文里有这个数字，但仓库和存档里都没有对应的代码、日志或引用。

## 效率表（论文 Table 4 / Table 5 / 摘要，checklist 2.1–2.3）

| 方法 | 论文旧数字的出处 | 新数字的出处 |
|---|---|---|
| FA-QFormer | 未知：没有测速或显存脚本，也没有日志 | 自跑：`repro/bench/efficiency.py`，结果在 `repro/bench/results/`，说明见 `docs/efficiency.md` |
| MA-LMM | 未知 | 自跑：上游代码 boheumd/MA-LMM@ffe9fa9，脚本和结果同上 |
| Dense | 未知 | 自跑：`qformer_attn_type=dense`，脚本和结果同上 |
| Performer | 未知：仓库里没有 Performer 的代码 | 自跑：`qformer_attn_type=performer`，脚本和结果同上 |
| Longformer | 未知：仓库里没有代码 | 自跑：`qformer_attn_type=longformer`，脚本和结果同上 |
| SeerAttention | 未知：仓库里没有代码 | 自跑：`qformer_attn_type=seer`，脚本和结果同上 |
| MMInference | 未知：仓库里没有代码 | 自跑：`qformer_attn_type=mminference`，脚本和结果同上 |
| Video-LLaMA | 未知 | 见 `docs/efficiency.md` 的「Video-LLaMA」一节 |

## 精度表中的自跑基线（checklist 5.2）

checklist 5.2 认定 Dense、Performer、Longformer、SeerAttention、MMInference 这 5 个基线的精度是论文作者自己跑的。但仓库和存档里都没有它们的代码、配置、日志或预测文件，所以论文里这些数字的出处一律记为「未知」。

| 方法 | 论文旧数字 | 新数字 |
|---|---|---|
| Dense / Performer / Longformer / SeerAttention / MMInference，各数据集 | 未知 | 未验证。训练脚本是 `repro/baselines/train_breakfast.sh`（Breakfast，`METHOD=<qformer_attn_type>`），没有跑。原因见 `docs/efficiency.md` 的「基线精度」一节 |

## 其他方法（MA-LMM、Video-LLaMA 及其他已发表模型）

精度表里其他已发表模型的数字，论文应当是从原论文引用的。但论文没有写明引用的是原论文的哪张表。需要作者逐列核对后补上引用，在核对之前记为「未知」。
