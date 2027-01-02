# 论文修改稿

每节对应论文的一张表或一个小节，格式为「旧 → 新」，并给出来源文件和行号。原始数字无法溯源，**不要试图对齐**。凡是没有实测的值都写「未验证」。

「旧」值已对照论文的 Overleaf 源文件核过。用的是 2025-11-14 最后修改的版本；项目里有两份正文，差别只在引言和预备知识，这里以较新的一份为准，文中「第 N 行」都指它的行号。论文源文件不放进本仓库。

表号：这一版把数据集表（复现清单里的 Table 1）整段注释掉了，所以编译出来的表号都比清单小 1，例如清单的 Table 2 编译后是 Table 1。下文沿用清单的表号。

## Table 1：LongVideoBench 列

- **旧**：论文里没有 LongVideoBench 的任何数值。它只出现在两处：被注释掉的数据集表（第 281 行，规模一栏写的是「...」），以及 4.2 节的一句话（第 268 行）："We validate our claims on modern long-video benchmarks, including HourVideo and LongVideoBench"。原仓库里也没有对应的代码、配置或日志（checklist 7.1）。
- **新**：FA-QFormer（MSVD-QA 训练的 checkpoint，不在 LongVideoBench 上训练）**20.72**，随机猜 21.33，1337 题里 749 个回答没有选项字母。零样本（不加载 checkpoint）**22.51**，515 个回答没有选项字母，比随机猜高约 1 个标准误。两者都在随机水平，不能支持第 268 行的说法。来源：`repro/accuracy/results/lvb_msvdqa_fa_qformer/val_epoch0_metrics.json`、`repro/accuracy/results/lvb_zeroshot_fa_qformer/val_epoch0_metrics.json`，`docs/accuracy.md`「LongVideoBench」。建议删掉第 268 行里的 "and LongVideoBench"；如果保留，必须写明这是随机水平（见下面 4.2 的写法）。
- 如果要在表里报这个数，加进 Table 2 的 Long-Video QA 一组，表注写："LongVideoBench: accuracy on the official validation split (1,337 questions, without subtitles, `longvideobench_val_v` protocol), 100 uniformly sampled frames; FA-QFormer is evaluated without training on LongVideoBench, which has no training split."

## Table 1：Breakfast 列

- **旧**：Table 1 列出了 Breakfast，但没有对应的数字（`docs/findings.md` 第 5 条）。
- **新**：FA-QFormer **92.11** top-1（top-5 99.15），MA-LMM **91.55**（top-5 99.72），Dense **92.11**（top-5 99.72）。20 epoch，100 帧，memory bank 20，有效 batch 72（FA-QFormer 4 × RTX 4090 D × batch 9 × accum 2；MA-LMM 1 × RTX 4090 D × batch 9 × accum 8；Dense 1 × RTX 4090 D × batch 3 × accum 24）。FA-QFormer 与 Dense 一样；FA-QFormer 与 MA-LMM 差 0.56 个点（355 个视频里 2 个），在噪声范围内。来源：`repro/accuracy/results/breakfast_fa_qformer/summary.json`、`repro/accuracy/results/breakfast_upstream/summary.json`、`repro/accuracy/results/breakfast_dense/summary.json`，`docs/accuracy.md`「Breakfast」。
- 表注加上："Breakfast: top-1 accuracy of the first of 5 beams against the activity name on the 355 validation videos, which the dataset config also uses as the test set; 100 frames, memory bank 20, 20 epochs."

## Section 4.2：LongVideoBench 的描述

- **旧**：4.2 节说在 LongVideoBench 上做了评测，但没有任何代码或数据定义能支撑这句话。
- **新**（只在保留 LongVideoBench 时用；数字是本次实测）："We further evaluate on LongVideoBench [cite], which contains 3,763 videos up to one hour long and 6,678 multiple-choice questions. As the test labels are withheld and no training split is provided, we report zero-shot accuracy on the validation split (1,337 questions). Following the official lmms-eval protocol, each question lists its candidates as lettered options and the model answers with a letter; we use greedy decoding with at most 32 new tokens and take the first option letter in the response as the prediction. Without training on LongVideoBench, FA-QFormer reaches 22.51% overall accuracy zero-shot (20.11 / 25.00 / 19.90 / 24.47% on the 15 s / 60 s / 600 s / 3600 s duration groups) and 20.72% from its MSVD-QA checkpoint, both at the 21.33% expected from random guessing; the model does not follow the lettered-option format, and 39% and 56% of its answers, respectively, contain no option letter."
- 来源：`code/gpu-67/data/prepare_mcq.py`（prompt），`code/gpu-67/lavis/datasets/datasets/mcq_video_datasets.py`（解析和指标），`code/gpu-67/lavis/projects/malmm/qa_longvideobench.yaml`（解码参数）。

## Table 2：MSVD-QA

- **旧**：未验证（论文的这一格没有在本仓库里核过，需要对照 Overleaf 源文件补上行号和数值）。
- **新**：FA-QFormer **59.03** test top-1（top-5 83.73），MA-LMM（上游 `ffe9fa9`，同设置重跑）**60.31**（top-5 84.13）。5 epoch，20 帧，memory bank 10，有效 batch 72，val 选 epoch（FA-QFormer epoch 3，MA-LMM epoch 1），再在 test（13157 题）上评一次。这次 FA-QFormer 比 MA-LMM 低 1.28 个点；正文若有 FA-QFormer 在 MSVD-QA 上更好的说法，要随之改（未核）。来源：`repro/accuracy/results/msvd_qa_fa_qformer/summary.json`、`repro/accuracy/results/msvd_qa_upstream/summary.json`，`docs/accuracy.md`「MSVD-QA」。
- 表注加上："MSVD-QA: top-1 accuracy (first of 5 beams equals the answer) on the 13,157 test questions, using the checkpoint with the best validation accuracy; 20 frames, memory bank 10, 5 epochs, effective batch 72."

## Table 2：HourVideo

- **旧**：FASMM 53.1（第 325 行）。正文还引用了两次：第 300 行 "FASMM achieves 53.1% accuracy, surpassing all competitors"，第 617 行 "+4.2% on HourVideo vs. SeerAttention"。同一列里 Dense 和 Video-LLaMA 标的是 OOM，其余基线是 40.5–48.9。这些数字都无法溯源（checklist 3.2）。
- **新**：未验证。HF 下载条款已经同意，视频还要等 Ego4D 许可，需要 owner 本人签字（`docs/datasets_new.md` §1）。拿到数据后，用 `code/gpu-67/run_scripts/hourvideo/test.sh` 在 dev 集上评测，数字取 `agg_metrics`。
- 表注替换为："HourVideo: accuracy on the development set (50 videos), excluding the questions whose options are images (navigation and spatial-layout tasks); 100 uniformly sampled frames."
- 被排除的题数以 `skipped_image_option_qids.json` 为准，未验证。

## Table 4：1,000 帧效率（checklist 2.1）

- **旧**：1,000 帧的效率数字分散在两张表和一段正文里，都找不到对应的脚本或日志（checklist 2.1）：
  - Table 4（第 430–449 行）：7 行，即 Dense、Video-LLaMA、MA-LMM、Performer、Longformer、SeerAttention、FASMM，**没有 MMInference**。只有 FLOPs (T)、Memory (GB)、Latency (ms/frame) 三列。FASMM 为 3.2 T、5.6 GB、3.4 ms/f，Dense 为 15.2 T、49.2 GB、26.3 ms/f。
  - Table 2 的前三列（第 313–325 行）：8 个方法的 Params、Mem. (GB)（1000 帧峰值显存）、Speed (f/s)。FASMM 为 7.6B、5.6 GB、295 f/s。
  - 4.4 节正文（第 367 行）：FLOPs 降 4.75×、峰值显存降 8.8×、延迟快 7.7×，就是 Table 4 里 15.2/3.2、49.2/5.6、26.3/3.4 的比值。
  - 论文没有「prefill 加速比」这一列，prefill 只出现在摘要的 5.7× 里（见下面「加速比」一节）。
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
- Table 2 的 Params、Mem.、Speed 三列也换成上表的实测值。参数量是 7.93B，不是 7.6B。
- FLOPs 和论文差一个数量级以上（Dense：论文 15.2 T，实测 738 T）。实测统计的是包括 ViT 和 LLM 在内的全模型，论文没有写它统计的范围。
- 正文里凡是说 FA-QFormer 在 1,000 帧时比 Dense 或其他基线更快的句子，都要改写或删掉：实测它比 Dense 慢。原因见 `docs/efficiency.md`「怎么读这张表」。

## Table 5：10k / 32k 帧

- **旧**：Table 5（第 474–486 行）里 FASMM 10,000 帧 61.8、32,000 帧 55.4，表注写的是 HourVideo 上的准确率。同表还给了 MA-LMM、Performer、Longformer、SeerAttention 的准确率。这些都无法溯源。另外，Table 2 里 FASMM 在 HourVideo 上是 53.1，比这里帧数更多时的 61.8 和 55.4 都低，论文没有解释。
- **新**：未验证。阻塞原因同 Table 2。另有两个前提：
  1. 帧数超过 120 时要放大零初始化的 `image_pe`（`code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:115-116`），所以只能从 InstructBLIP 权重零样本评测，不能加载按 120 帧训练的 checkpoint；
  2. 按实测的单题耗时外推，dev 全集在 10k 帧下约 380 GPU·h，32k 帧下约 1160 GPU·h（外推，未验证）。
- 显存是否 OOM：在假样本上实测（RTX 4090 D 48 GB），10k 帧和 32k 帧都没有 OOM。PyTorch max mem 分别为 22645 和 35517 MiB，nvidia-smi 峰值分别为 33654 和 48202 MiB；每题耗时分别为 1152 s 和 3538 s。准确率仍然未验证，见 `docs/datasets_new.md` §5。
- 如果保留这张表，正文要写明帧数、子集大小、GPU 型号和显存；如果做不了，就删掉这张表和正文里的对应句子。

## Table 5：10k / 32k 帧的显存和 OOM（checklist 2.2）

本节只讲显存和 OOM，上一节讲精度，两节互不替代。

- **旧**：Table 5（第 474–480 行）：Dense 和 Video-LLaMA 在 10k、32k 帧都 OOM，MA-LMM 在 32k 帧 OOM，Performer 和 Longformer 在 32k 帧分别是 135.8 GB 和 142.3 GB。表注只写了 "OOM: Out of Memory"。80 GB 出现在正文第 369 行："all baselines except SeerAttention run out of memory (OOM) on an 80GB GPU at 32,000 frames"。这几处互相矛盾：
  - 正文说除 SeerAttention 外都 OOM，表里 Performer 和 Longformer 却给了显存和精度；
  - 135.8 GB 和 142.3 GB 都超过了 80 GB；
  - 4.1 节（第 261 行）又说所有实验都在 4 张 RTX 4090D 上做。
  论文也没有给出脚本或硬件记录（checklist 2.2）。
- **新**：在 RTX 4090 D 48 GB 上测（`docs/efficiency.md`「10,000 帧和 32,000 帧」一节）。7 个方法在 10k 帧和 32k 帧时都**没有 OOM**。峰值显存在 10k 帧时为 21.1–21.3 GiB，32k 帧时为 33.4–33.6 GiB（`torch.cuda.max_memory_allocated`，已包含 5.6 / 17.9 GiB 的输入视频），各方法相差不到 0.2 GiB。Performer 32k 帧时 34,332 MiB，Longformer 34,412 MiB。
- 表注替换为："Peak GPU memory (torch.cuda.max_memory_allocated, input video included) of one video at 10,000 and 32,000 frames on one RTX 4090 D 48 GB; no method runs out of memory, since the Q-Former attention spans at most the 20-frame memory bank."
- 论文的 80 GB 设置无法复现：我们能用到的 GPU 里没有 80 GB 的卡（A100-SXM 64 GB、RTX 4090 D 48 GB、RTX A6000 48 GB）。正文要写明 GPU 型号和显存大小。

## Table 6：三条路径的消融

- **旧**：10 行（Dense、A1–A8、完整模型）的精度、显存和速度都无法溯源（`docs/findings.md` 第 1 条：没有 profiling 输出，也没有对应日志）。
- **新**：逐行出结果，见下面的「已测」表；没测的行仍是未验证。4 卡一直凑不齐，改成每行单卡（gpu-94 GPU 2 / 3 / 5 的 `jobs94_g*.txt`）、batch 9 × accum 8 = 72，与 4 卡 recipe 的有效 batch 相同。每行用 `repro/accuracy/ablation.sh`，行名与开关对应如下（开关在 `my_nsa.py:70-71`，默认值等于完整模型）：

| 行 | `ROW` | 设置 |
|---|---|---|
| Dense | `dense` | `model.qformer_attn_type dense` |
| A1 G | `a1_G` | `pathways cmp` |
| A2 L | `a2_L` | `pathways win` |
| A3 S | `a3_S` | `pathways slc` |
| A4 G+L | `a4_GL` | `pathways cmp,win` |
| A5 G+S | `a5_GS` | `pathways cmp,slc` |
| A6 L+S | `a6_LS` | `pathways slc,win` |
| A7 固定门控 | `a7_fixed_gate` | `fixed_gates True`（三路等权） |
| A8 随机选块 | `a8_random_blocks` | `random_selection True` |
| 完整模型 | `full` | 无改动（w=32、l=8、d=8、块大小 16、k=4） |

- 表注写："Ablations on Breakfast (substituting LVU), 100 frames, memory bank 20, **5 epochs** (the main Breakfast run uses 20), one RTX 4090 D per row, batch 9 with 8-step gradient accumulation (effective batch 72, as in the 4-GPU recipe); accuracy is val top-1, memory is the peak GPU memory during training (the "max mem" of the training log), speed is training seconds per iteration (9 videos)." 论文原写的是 LVU；LVU 全部 7 个任务排在第 4 位，时间不够在 LVU 上再跑 10 行，所以换成 Breakfast。
- 精度、峰值显存、速度都从同一个 run 的 `log.txt` 取（`repro/accuracy/summarize.py`）。

已测（Breakfast，5 epoch，单张 RTX 4090 D，batch 9 × accum 8；Breakfast 的 val 和 test 是同一个划分，所以两者相同）：

| 行 | val top-1 / top-5 | 峰值显存 (GiB) | s/iter | 结果目录 |
|---|---|---|---|---|
| 完整模型 (`full`) | 87.61 / 99.72 | 37.5 | 15.84 ⚠ | `repro/accuracy/results/abl_full` |
| Dense 自注意力 (`dense`) | 85.07 / 99.72 | 31.0 | 9.66 ⚠ | `repro/accuracy/results/abl_dense` |

⚠ 速度来自共用卡（`full` 时同卡有他人约 4 GB 的进程，`dense` 时同卡也有他人的进程），只能用来估计时间，不能当效率数据。表注里的速度列要么在独占卡上重测，要么删掉。

2027-01-02 18:18：`a1_G` 启动一分钟后 OOM（同卡他人的 vLLM 在我们启动后涨到 42.5 GB），没有结果；队列已重启，等 GPU 2 再有 42 GB 空闲才继续（`gpu-94:/mnt/HDD3_2TB/zechuan/faq_acc/logs/g2/abl_a1_G.oom1.log`）。

## Table 7：超参数敏感性（按代码默认值重新设计）

- **旧**：论文的取值（l = 32–128，w = 256–1024）与代码对不上。Q-Former 每次注意力的 key 最多约 924 个，w = 1024 已经比整个序列还长；清单写「7 组」，论文 Table 7 实际有 9 行（3 条路径各 3 组）。显存序列无法溯源（`docs/findings.md` 第 1 条）。
- **新**：未验证，已排队（同上，`abl_ld4`、`abl_ld16`、`abl_k2`、`abl_k8`、`abl_w16`、`abl_w64`）。围绕代码默认值（w=32、l=8、d=8、块大小 16、k=4；`Qformer.py:508-512`）一次只改一个因素，其余保持默认，默认值那一行就是 Table 6 的「完整模型」：

| 因素 | 取值（粗体为默认） | `ROW` |
|---|---|---|
| 压缩块 (l, d) | (4, 4)，**(8, 8)**，(16, 16) | `ld4`、`full`、`ld16` |
| 选中块数 k（块大小 16） | 2，**4**，8 | `k2`、`full`、`k8` |
| 滑动窗口 w | 16，**32**，64 | `w16`、`full`、`w64` |

- 共 7 个不同配置（9 格里 3 个默认格是同一个 run）。设置同 Table 6：Breakfast，5 epoch，表注同上。
- 正文里描述 Table 7 的句子（「w 取 256–1024」之类）要一起改成上面的取值。

## Table 8：各类视频的门控权重

- **旧**：五类视频（Action-heavy、Dialog-heavy、Scene-transition、Static-scene、Mixed-content）在 Global / Local / Salient 三条路径上的平均门控权重（%）：25.3/45.2/29.5、18.7/35.8/45.5、42.1/28.3/29.6、38.9/41.2/19.9、32.5/36.8/30.7，平均 31.5/37.5/31.0。论文没写视频从哪个数据集来、怎么分类，也没有数据。
- **新**（LVU scene，10 epoch 的 FA-QFormer checkpoint，105 个 val 视频）：五类都是 **33.8 / 33.1 / 33.0**（Global / Local / Salient，%），平均 33.8 / 33.1 / 33.0；视频之间几乎没有差别（任一层、头、路径的标准差不超过 0.24 个点）。来源：`repro/analysis/results/lvu_scene/table8.md`，`docs/analysis.md`「实测（2027-01-02）」。门控接近均匀，论文的规律没有复现；第 540 行对 Table 8 的解读要按这个结果重写（或者说明门控在这个设置下没有学出按视频类型的偏好），Figure 5 的解读也要对照。原计划如下：owner 同意重做：按事先登记的规则（`repro/analysis/classification_rules.json`：运动量、镜头切换率、语音占比，阈值取 LVU val 上的分位数）给 LVU val 视频分类，再用 LVU 上训练的 FA-QFormer checkpoint 统计每个视频的门控权重（`repro/analysis/gate_stats.py`）。方法和命令见 `docs/analysis.md`。
- 表注改为："Mean gate weight (%) of each pathway on LVU val, averaged over the 32 queries, all frames, layers and heads of each video, then over the videos of each type. Video types are assigned by fixed rules on frame-difference motion, shot-cut rate and voice activity (thresholds: quartiles over LVU val); Mixed-content means no rule or more than one rule applies. Average: mean of the five rows."
- 分类规则要写进正文或附录（与 json 一致）。
- **风险**：论文的规律（对话类偏 Salient、转场类偏 Global 等）不一定能复现。复现不出来时，第 540 行对 Table 8 的解读要按实测重写，不能为了贴近论文去调分类规则。
- Local 和 Salient 两列对应哪条路径要按论文第 3 节的定义核对一次：代码里 `my_nsa.py:51` 的注释是 "compressed G, selected L, sliding S"，脚本目前按 Global = 压缩、Salient = 选块、Local = 滑动窗口来对应。

## Table 9：超参数

代码里实际生效的值是 Q-Former 自注意力层 `SparseAttention` 的默认值。没有任何 yaml 或运行脚本覆盖这些值（`model.qformer_attn_type` 默认就是 `fa_qformer`，即这条路径）：在 `code/gpu-67` 下 grep，除了 Qformer.py 没有其他地方设置它们。

论文 Table 9 在第 662–682 行。

| 符号 | 旧（论文 Table 9） | 新（代码） | 来源 |
|---|---|---|---|
| 滑动窗口 w | 512 | 32 | `code/gpu-67/lavis/models/blip2_models/Qformer.py:508` |
| 压缩块大小 l | 64 | 8 | `Qformer.py:509` |
| 压缩块滑动步长 d | 32 | 8 | `Qformer.py:510` |
| 选择块大小 | （论文未单列） | 16 | `Qformer.py:511` |
| 选中块数 k | 16 | 4 | `Qformer.py:512` |
| 块表示 | 2-layer MLP | 2 层 MLP，和论文一致 | `my_nsa.py:171-176` |
| memory bank 长度 | （论文未列） | 20 | `code/gpu-67/run_scripts/lvu/train.sh:20`，`breakfast/train.sh:13`，`coin/train.sh:13` |
| 输入帧数 | （论文未列） | 100 | `lvu/train.sh:21`，`breakfast/train.sh:14`，`coin/train.sh:14` |

- 注 1：`Qformer.py:503` 有一行注释 `# (1) 512 32 16 64 16 (2)`，可能是旧配置的遗留。实际生效的是 508–512 行的默认值。
- 注 2：memory bank 长度和帧数是 LVU、Breakfast、COIN 的设置。MSRVTT、MSVD、ActivityNet QA 的脚本用的是 10 / 20，字幕任务用的是 40 / 80（见各自的 `run_scripts/*/train.sh`）。表里要么按数据集分行，要么注明适用范围。

## Appendix B.2：FASA 的 KV-cache 显存

- **旧**：附录 B（第 685–773 行）是 KV-cache 显存的理论推导。B.2（第 718–764 行）给视频和文本各用一套参数：视频 w_v = 256、d_v = 16、16 块 × 64 个 token，文本 w_t = 512、d_t = 16、8 块 × 32 个 token。它假设模型有 24 层、16 个头、d_k = 192、d_v = 128，序列长 40,000 个 token，算出每层 46.57 MB。和标准注意力的 9.83 GB 相比是 8.78×，就是摘要（第 81 行）和引言（第 104 行）里的「KV-cache 降 8.8×」。
- 这段推导和代码对不上：
  1. 假设的模型尺寸不对应代码里的任何模块：Q-Former 是 12 层、12 个头、每头 64 维，Vicuna-7B 是 32 层、32 个头、每头 128 维。
  2. Q-Former 里没有 40,000 个 token 的序列。自注意力的 key 数被 memory bank 限制住，训练时实测是 924 个（`docs/smoke_run.md`）。
  3. 代码没有只存稀疏的 KV：`SparseAttention` 缓存了完整的 k、v，另外还存压缩后的 ck、cv（`my_nsa.py:399`）。原快照 `6b60b38` 也一样，存的是 `cache_kv` 和 `cache_compressed_kv`。选块路径本来就要读原始的 k、v，所以 KV-cache 比 Dense 还大。
  4. 代码里没有视频、文本两套参数，即没有 w_v、w_t、d_v、d_t，只有一组 w = 32、l = 8、d = 8、k = 4、块大小 16。
- 另外，Table 2 的峰值显存比 49.2/5.6 = 8.79，和这里理论推出的 8.78 几乎相同。实测各方法的峰值显存相差不到 1%（16.3–16.4 GB）。
- **新**：删掉附录 B，也删掉摘要、引言和第 300 行里「KV-cache 降 8.8×」「峰值显存降 8.8×」的说法。如果要保留一段实现细节，用下面这段："The sparse self-attention in every Q-Former layer uses a sliding window of w = 32 tokens, compression blocks of l = 8 tokens with stride d = 8, and selects the top k = 4 blocks of 16 tokens each (`Qformer.py:508-512`). For LVU, Breakfast and COIN we sample 100 frames per video and keep a memory bank of 20 (`run_scripts/{lvu,breakfast,coin}/train.sh`)."
- 删掉 w_v 和 d_v 这两个符号：代码里没有单独的视觉分支窗口或步长，Q-Former 只有一组 SparseAttention 参数。

## 摘要和 Table 4 的加速比（checklist 2.3）

- **旧**：摘要（第 81 行）和引言的第 3 条贡献（第 104 行）写的是 "5.7× speedup in pre-fill latency"，论文里没有任何表或正文给出这个数的来源。4.4 节（第 367 行）写的是 "7.7× latency improvement"，即 Table 4 的 26.3/3.4。找不到脚本，也看不出测的是完整模型还是只有 Q-Former。
- **新**：这两个数**没有复现**。实测 FA-QFormer 相对 Dense 的倍数（Dense 时间 ÷ FA-QFormer 时间，RTX 4090 D）：1,000 帧时全模型 0.45×、Q-Former 0.30×、自注意力 0.15×；10k 帧时为 0.50× / 0.34× / 0.18×；32k 帧时为 0.45× / 0.30× / 0.16×。小于 1× 表示比 Dense 慢。来源：`docs/efficiency.md`「加速比」一节。
- 摘要和正文里的 5.7×、7.7× 要删掉，或者换成上面的实测值并写明测量范围。

## 精度表中的自跑基线（checklist 5.2）

- **旧**：Dense、Performer、Longformer、SeerAttention、MMInference 在各数据集上的精度。仓库里没有它们的代码、配置、日志或预测，出处一律记为「未知」（`docs/baseline_sources.md`）。
- **新**：未验证。5 个基线的代码已经补上（`qformer_attn_type`，`docs/baselines.md`），Breakfast 的训练脚本是 `repro/baselines/train_breakfast.sh`，但没有跑：一个方法约需 118 GPU·h（外推），超出本任务的算力上限，见 `docs/efficiency.md`「基线精度」一节。
- 在跑出结果之前，精度表里这 5 行要删掉，或者标成未验证。

## 正文和代码的其他不一致

对照论文源文件逐条核过。行号是论文源文件的行号，代码行号以当前 main 为准。

| 第几行 | 论文 | 代码或实测 | 怎么改 |
|---|---|---|---|
| 102 | 贡献列表写 compressed、selected、sliding window 三条路径分别建模 local、global、salient | 第 3.1 节和代码都是 compressed = Global、selected = Salient、sliding = Local | 把第 102 行改成 global、salient、local 的顺序 |
| 181 | FASA 同时用在 cross-attention 和 self-attention 上 | 只替换了 self-attention。cross-attention 用的还是原来的 `BertSelfAttention`（`Qformer.py:497-498`） | 改成只用在 self-attention 上 |
| 197 | φ(X) = MLP(块内平均 + PE) | 把整个窗口的 l 个 token 拼起来，加上可学习的块内位置后过 MLP，没有平均（`my_nsa.py:125-141`、`220-225`） | 按代码改写公式 |
| 224 | s_j = q^T W_ψ r(B_j)，双线性打分 | 把 q 和 r(B_j) 拼起来过 2 层 MLP，最后接 Sigmoid（`my_nsa.py:180-185`）。r(B_j) 由压缩 token 过 2 层 MLP 得到（`171-176`、`239`），每个窗口打分后在块内取平均（`244`） | 按代码改写公式 |
| 228–230 | 训练时用 Gumbel-Softmax，推理时用 hard top-k | 训练和推理都取 top-k。训练时 logits 加 Gumbel 噪声，softmax 概率以直通方式作为门控（`my_nsa.py:255-269`）；温度和打分缩放都是可学习的（`188-191`） | 按代码写清楚 |
| 261 与 369 | 4.1 节说所有实验都在 4 张 RTX 4090D 上做，4.4 节说 OOM 是在 80 GB 的卡上 | 实测用的是 RTX 4090 D 48 GB | 统一写实际硬件 |
| 265 | 用自定义 Triton kernel 进一步降低显存 | Triton 只用于选块路径（`my_nsa.py:343-349`），压缩路径和滑动窗口是 PyTorch 实现。实测整步只快约 2%（`docs/smoke_run.md`） | 改写或删掉 |
| 349、350、353 | LVU 表的平均分：MA-LMM 63.0，LongVU 62.1，FASMM 66.1 | 用表里 7 项算平均：MA-LMM 63.4，LongVU 61.9，FASMM 66.5。MA-LMM 的 Relation 如果按 58.2 算，平均正好是 63.0（还要对照 MA-LMM 原论文再核对一次） | 重新抄写并计算 |
| 353 | FASMM 的年份写的是 2026 | — | 改成投稿年份 |
| 617 | "+3.1% on LVU ... vs. SeerAttention" | 66.1 − 61.5 = 4.6；3.1 是相对 MA-LMM（63.0）的差 | 改正 |
| 204–205（Figure 5） | 滑动窗口注意力的平均热图 | 图的上三角（query 看后面的 key）有亮点。代码里的窗口是因果的（`my_nsa.py:102-108`，`Qformer.py` 里 `causal = True`），上三角应该全是 0。所以这张图不是这份代码的滑动窗口画出来的 | 用真实模型重画（`repro/analysis/attn_maps.py fig5`，见 `docs/analysis.md`），或者删掉 |
