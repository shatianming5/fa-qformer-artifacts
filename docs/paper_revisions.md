# 论文修改稿

每节对应论文的一张表或一个小节，格式为「旧 → 新」，并给出来源文件和行号。原始数字无法溯源，**不要试图对齐**。凡是没有实测的值都写「未验证」。

本仓库里没有论文源文件。下面的「旧」值引用自 checklist 核对报告（`/home/ubuntu/reports/fa-qformer/checklist_report.html` 的 3.2、4.3、7.1 行）。

## Table 1：LongVideoBench 列

- **旧**：论文 Table 1 里 LongVideoBench 一列的数值。仓库里没有任何对应的代码、配置或日志（checklist 7.1）。
- **新**：未验证。数据集访问被阻塞（HF gate 未接受），见 `docs/datasets_new.md` §1。拿到数据后，用 `code/gpu-67/run_scripts/longvideobench/test.sh` 在 val（1337 题）上评测，填入 `*_metrics.json` 里的 `agg_metrics`。如果最终拿不到数据，就删掉这一列。
- 表注替换为："LongVideoBench: accuracy on the official validation split (1,337 questions, without subtitles, `longvideobench_val_v` protocol), 100 uniformly sampled frames; FA-QFormer is evaluated without training on LongVideoBench, which has no training split."

## Section 4.2：LongVideoBench 的描述

- **旧**：4.2 节说在 LongVideoBench 上做了评测，但没有任何代码或数据定义能支撑这句话。
- **新**（数字待补，未验证）："We further evaluate on LongVideoBench [cite], which contains 3,763 videos up to one hour long and 6,678 multiple-choice questions. As the test labels are withheld and no training split is provided, we report zero-shot accuracy on the validation split (1,337 questions). Following the official lmms-eval protocol, each question lists its candidates as lettered options and the model answers with a letter; we use greedy decoding with at most 32 new tokens and take the first option letter in the response as the prediction. FA-QFormer reaches 未验证% overall accuracy (未验证 / 未验证 / 未验证 / 未验证 % on the 15 s / 60 s / 600 s / 3600 s duration groups)."
- 来源：`code/gpu-67/data/prepare_mcq.py`（prompt），`code/gpu-67/lavis/datasets/datasets/mcq_video_datasets.py`（解析和指标），`code/gpu-67/lavis/projects/malmm/qa_longvideobench.yaml`（解码参数）。

## Table 2：HourVideo

- **旧**：53.1（无法溯源，checklist 3.2）。
- **新**：未验证。阻塞原因是 HF gate 未接受、Ego4D 许可未签，见 `docs/datasets_new.md` §1。拿到数据后，用 `code/gpu-67/run_scripts/hourvideo/test.sh` 在 dev 集上评测，数字取 `agg_metrics`。
- 表注替换为："HourVideo: accuracy on the development set (50 videos), excluding the questions whose options are images (navigation and spatial-layout tasks); 100 uniformly sampled frames."
- 被排除的题数以 `skipped_image_option_qids.json` 为准，未验证。

## Table 5：10k / 32k 帧

- **旧**：10,000 帧 61.8，32,000 帧 55.4（无法溯源）。
- **新**：未验证。阻塞原因同 Table 2。另有两个前提：
  1. 帧数超过 120 时要放大零初始化的 `image_pe`（`code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:115-116`），所以只能从 InstructBLIP 权重零样本评测，不能加载按 120 帧训练的 checkpoint；
  2. 按实测的单题耗时外推，dev 全集在 10k 帧下约 380 GPU·h，32k 帧下约 1160 GPU·h（外推，未验证）。
- 显存是否 OOM：在假样本上实测（RTX 4090 D 48 GB），10k 帧和 32k 帧都没有 OOM。PyTorch max mem 分别为 22645 和 35517 MiB，nvidia-smi 峰值分别为 33654 和 48202 MiB；每题耗时分别为 1152 s 和 3538 s。准确率仍然未验证，见 `docs/datasets_new.md` §5。
- 如果保留这张表，正文要写明帧数、子集大小、GPU 型号和显存；如果做不了，就删掉这张表和正文里的对应句子。

## Table 9：超参数

代码里实际生效的值是 Q-Former 自注意力层 `SparseAttention` 的默认值。没有任何 yaml 或运行脚本覆盖这些值（`model.qformer_attn_type` 默认就是 `fa_qformer`，即这条路径）：在 `code/gpu-67` 下 grep，除了 Qformer.py 没有其他地方设置它们。

| 符号 | 旧（论文 Table 9） | 新（代码） | 来源 |
|---|---|---|---|
| 滑动窗口 w | 512 | 32 | `code/gpu-67/lavis/models/blip2_models/Qformer.py:508` |
| 压缩块大小 l | 64 | 8 | `Qformer.py:509` |
| 压缩块滑动步长 d | 32 | 8 | `Qformer.py:510` |
| 选择块大小 | （论文未单列） | 16 | `Qformer.py:511` |
| 选中块数 k | （以论文为准） | 4 | `Qformer.py:512` |
| memory bank 长度 | （以论文为准） | 20 | `code/gpu-67/run_scripts/lvu/train.sh:20`，`breakfast/train.sh:13`，`coin/train.sh:13` |
| 输入帧数 | （以论文为准） | 100 | `lvu/train.sh:21`，`breakfast/train.sh:14`，`coin/train.sh:14` |

- 注 1：`Qformer.py:503` 有一行注释 `# (1) 512 32 16 64 16 (2)`，可能是旧配置的遗留。实际生效的是 508–512 行的默认值。
- 注 2：memory bank 长度和帧数是 LVU、Breakfast、COIN 的设置。MSRVTT、MSVD、ActivityNet QA 的脚本用的是 10 / 20，字幕任务用的是 40 / 80（见各自的 `run_scripts/*/train.sh`）。表里要么按数据集分行，要么注明适用范围。

## Appendix B.2：实现细节

- **旧**：w_v = 256，d_v = 16。
- **新**："The sparse self-attention in every Q-Former layer uses a sliding window of w = 32 tokens, compression blocks of l = 8 tokens with stride d = 8, and selects the top k = 4 blocks of 16 tokens each (`Qformer.py:508-512`). For LVU, Breakfast and COIN we sample 100 frames per video and keep a memory bank of 20 (`run_scripts/{lvu,breakfast,coin}/train.sh`)."
- 删掉 w_v 和 d_v 这两个符号：代码里没有单独的视觉分支窗口或步长，Q-Former 只有一组 SparseAttention 参数。
