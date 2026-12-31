# 论文修改稿

每节对应论文的一张表或一个小节，格式为「旧 → 新」，并给出来源文件和行号。原始数字无法溯源，**不要试图对齐**。凡是没有实测的值都写「未验证」。

本仓库里没有论文源文件。下面的「旧」值引用自 checklist 核对报告（`/home/ubuntu/reports/fa-qformer/checklist_report.html` 的 3.2、4.3、7.1 行）。

## Table 1：LongVideoBench 列

- **旧**：论文 Table 1 里 LongVideoBench 一列的数值。仓库里没有任何对应的代码、配置或日志（checklist 7.1）。
- **新**：未验证。数据集访问被阻塞（HF gate 未接受），见 `docs/datasets_new.md` §1。拿到数据后，用 `code/gpu-67/run_scripts/longvideobench/test.sh` 在 val（1337 题）上评测，填入 `*_metrics.json` 里的 `agg_metrics`。如果最终拿不到数据，就删掉这一列。
- 表注替换为："LongVideoBench: accuracy on the official validation split (1,337 questions, without subtitles, `longvideobench_val_v` protocol), 100 uniformly sampled frames; FA-QFormer is evaluated without training on LongVideoBench, which has no training split."

## Table 1：Breakfast 列

- **旧**：Table 1 列出了 Breakfast，但没有对应的数字（`docs/findings.md` 第 5 条）。
- **新**：FA-QFormer **92.11** top-1（top-5 99.15），MA-LMM 未验证（排队中），Dense 未验证（排队中）。20 epoch，100 帧，memory bank 20，4 × RTX 4090 D，有效 batch 72。来源：`repro/accuracy/results/breakfast_fa_qformer/summary.json`，`docs/accuracy.md`「Breakfast」。
- 表注加上："Breakfast: top-1 accuracy of the first of 5 beams against the activity name on the 355 validation videos, which the dataset config also uses as the test set; 100 frames, memory bank 20, 20 epochs."

## Section 4.2：LongVideoBench 的描述

- **旧**：4.2 节说在 LongVideoBench 上做了评测，但没有任何代码或数据定义能支撑这句话。
- **新**（数字待补，未验证）："We further evaluate on LongVideoBench [cite], which contains 3,763 videos up to one hour long and 6,678 multiple-choice questions. As the test labels are withheld and no training split is provided, we report zero-shot accuracy on the validation split (1,337 questions). Following the official lmms-eval protocol, each question lists its candidates as lettered options and the model answers with a letter; we use greedy decoding with at most 32 new tokens and take the first option letter in the response as the prediction. FA-QFormer reaches 未验证% overall accuracy (未验证 / 未验证 / 未验证 / 未验证 % on the 15 s / 60 s / 600 s / 3600 s duration groups)."
- 来源：`code/gpu-67/data/prepare_mcq.py`（prompt），`code/gpu-67/lavis/datasets/datasets/mcq_video_datasets.py`（解析和指标），`code/gpu-67/lavis/projects/malmm/qa_longvideobench.yaml`（解码参数）。

## Table 2：HourVideo

- **旧**：53.1（无法溯源，checklist 3.2）。
- **新**：未验证。阻塞原因是 HF gate 未接受、Ego4D 许可未签，见 `docs/datasets_new.md` §1。拿到数据后，用 `code/gpu-67/run_scripts/hourvideo/test.sh` 在 dev 集上评测，数字取 `agg_metrics`。
- 表注替换为："HourVideo: accuracy on the development set (50 videos), excluding the questions whose options are images (navigation and spatial-layout tasks); 100 uniformly sampled frames."
- 被排除的题数以 `skipped_image_option_qids.json` 为准，未验证。

## Table 4：1,000 帧效率（checklist 2.1）

- **旧**：8 行（FA-QFormer、MA-LMM、Dense、Performer、Longformer、SeerAttention、MMInference、Video-LLaMA）的参数量、FLOPs、峰值显存、ms/f、f/s 和 prefill 加速比，以及 7.7×。都找不到对应的脚本或日志（checklist 2.1）。
- **新**：整张表换成 `docs/efficiency.md`「1,000 帧」一节的实测值（RTX 4090 D 48 GB，每个方法取 3 次运行的中位数；CSV 是 `repro/bench/results/efficiency_1k_4090d.csv`）。Video-LLaMA 这一行删掉，原因见 `docs/efficiency.md`「Video-LLaMA」一节。摘要如下：

| 方法 | 参数 (M) | FLOPs (TFLOP) | 峰值显存 (GiB) | ms/f | f/s | 相对 Dense（全模型） |
|---|---|---|---|---|---|---|
| FA-QFormer | 7,934.4 | 769.8 | 16.06 | 100.5 | 9.95 | 0.45× |
| MA-LMM | 7,913.2 | 696.6 | 15.89 | 42.9 | 23.33 | 1.04× |
| Dense | 7,919.5 | 738.4 | 15.98 | 44.8 | 22.33 | 1.00× |
| Performer | 7,919.5 | 762.2 | 15.98 | 413.4 | 2.42 | 0.11× |
| Longformer | 7,940.8 | 783.9 | 16.06 | 76.3 | 13.10 | 0.59× |
| SeerAttention | 7,924.3 | 738.6 | 16.00 | 55.0 | 18.17 | 0.81× |
| MMInference | 7,919.5 | 739.1 | 15.98 | 58.3 | 17.16 | 0.77× |

- 表注替换为："Inference cost of one 1,000-frame video (batch 1, 224×224, random frames) on one RTX 4090 D 48 GB: ViT and Q-Former over every frame with a 20-frame memory bank, then the LLM prefill and one generated token; median of 3 runs. Parameters exclude the frame position embedding. FLOPs are counted by PyTorch's FlopCounterMode (matmul, convolution and attention ops only; masked dense computation counted as dense; FA-QFormer on its PyTorch path). Peak memory is torch.cuda.max_memory_allocated, input video included. Speedup is relative to dense Q-Former self-attention."
- 正文里凡是说 FA-QFormer 在 1,000 帧时比 Dense 或其他基线更快的句子，都要改写或删掉：实测它比 Dense 慢。原因见 `docs/efficiency.md`「怎么读这张表」。

## Table 5：10k / 32k 帧

- **旧**：10,000 帧 61.8，32,000 帧 55.4（无法溯源）。
- **新**：未验证。阻塞原因同 Table 2。另有两个前提：
  1. 帧数超过 120 时要放大零初始化的 `image_pe`（`code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:115-116`），所以只能从 InstructBLIP 权重零样本评测，不能加载按 120 帧训练的 checkpoint；
  2. 按实测的单题耗时外推，dev 全集在 10k 帧下约 380 GPU·h，32k 帧下约 1160 GPU·h（外推，未验证）。
- 显存是否 OOM：在假样本上实测（RTX 4090 D 48 GB），10k 帧和 32k 帧都没有 OOM。PyTorch max mem 分别为 22645 和 35517 MiB，nvidia-smi 峰值分别为 33654 和 48202 MiB；每题耗时分别为 1152 s 和 3538 s。准确率仍然未验证，见 `docs/datasets_new.md` §5。
- 如果保留这张表，正文要写明帧数、子集大小、GPU 型号和显存；如果做不了，就删掉这张表和正文里的对应句子。

## Table 5：10k / 32k 帧的显存和 OOM（checklist 2.2）

本节只讲显存和 OOM，上一节讲精度，两节互不替代。

- **旧**：Performer 135.8 GB、Longformer 142.3 GB 等显存值，设置写的是 80 GB 的卡（checklist 2.2）。超过 80 GB 却仍然报了精度，前后矛盾，也没有脚本或硬件记录。
- **新**：在 RTX 4090 D 48 GB 上测（`docs/efficiency.md`「10,000 帧和 32,000 帧」一节）。7 个方法在 10k 帧和 32k 帧时都**没有 OOM**。峰值显存在 10k 帧时为 21.1–21.3 GiB，32k 帧时为 33.4–33.6 GiB（`torch.cuda.max_memory_allocated`，已包含 5.6 / 17.9 GiB 的输入视频），各方法相差不到 0.2 GiB。Performer 32k 帧时 34,332 MiB，Longformer 34,412 MiB。
- 表注替换为："Peak GPU memory (torch.cuda.max_memory_allocated, input video included) of one video at 10,000 and 32,000 frames on one RTX 4090 D 48 GB; no method runs out of memory, since the Q-Former attention spans at most the 20-frame memory bank."
- 论文的 80 GB 设置无法复现：我们能用到的 GPU 里没有 80 GB 的卡（A100-SXM 64 GB、RTX 4090 D 48 GB、RTX A6000 48 GB）。正文要写明 GPU 型号和显存大小。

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

## 摘要和 Table 4 的加速比（checklist 2.3）

- **旧**：摘要 5.7×，Table 4 7.7×。找不到脚本，也看不出测的是完整模型还是只有 Q-Former。
- **新**：这两个数**没有复现**。实测 FA-QFormer 相对 Dense 的倍数（Dense 时间 ÷ FA-QFormer 时间，RTX 4090 D）：1,000 帧时全模型 0.45×、Q-Former 0.30×、自注意力 0.15×；10k 帧时为 0.50× / 0.34× / 0.18×；32k 帧时为 0.45× / 0.30× / 0.16×。小于 1× 表示比 Dense 慢。来源：`docs/efficiency.md`「加速比」一节。
- 摘要和正文里的 5.7×、7.7× 要删掉，或者换成上面的实测值并写明测量范围。

## 精度表中的自跑基线（checklist 5.2）

- **旧**：Dense、Performer、Longformer、SeerAttention、MMInference 在各数据集上的精度。仓库里没有它们的代码、配置、日志或预测，出处一律记为「未知」（`docs/baseline_sources.md`）。
- **新**：未验证。5 个基线的代码已经补上（`qformer_attn_type`，`docs/baselines.md`），Breakfast 的训练脚本是 `repro/baselines/train_breakfast.sh`，但没有跑：一个方法约需 118 GPU·h（外推），超出本任务的算力上限，见 `docs/efficiency.md`「基线精度」一节。
- 在跑出结果之前，精度表里这 5 行要删掉，或者标成未验证。
