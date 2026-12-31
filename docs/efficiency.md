# 效率实测（checklist 2.1 / 2.2 / 2.3）

本文所有数字都是在我们自己的机器上重新测得的。论文里的旧数字找不到来源，**这里不去对齐**。凡是没有测到的项，一律写 `未验证`。

## 怎么测

- 脚本是 `repro/bench/efficiency.py`。每个方法单独起一个进程，每行结果追加写进 CSV。CSV 的列里带着完整命令、GPU 型号、驱动版本、torch 版本、主机名和代码 SHA。各列的含义写在脚本开头的 docstring 里。
- 测的是什么：一个 batch 只放 1 个视频，帧是随机的 224×224 fp32 张量，事先放在 GPU 上。调用一次 `model.generate(num_beams=1, max_length=1)`，也就是每一帧都过一遍 ViT 和 Q-Former（memory bank 为 20 帧），然后 LLM 做 prefill 并生成 1 个 token。外面不套 autocast，这和代码里评测时的走法一致：ViT 和 LLM 在模型内部用 fp16 autocast，Q-Former 用 fp32。
- 各方法只有 `qformer_attn_type` 不同（见 `docs/baselines.md`），其余全部相同：Vicuna-7B v1.1、`num_query_token 32`、`memory_bank_length 20`、`vit_precision fp16`。FA-QFormer 测时间时用 Triton kernel（`use_triton_kernel=True`）。MA-LMM 用的是上游代码 boheumd/MA-LMM@ffe9fa9e，未作修改。为了让它在 transformers 4.46 下也只生成 1 个 token，bench 把 `llm_model.generate` 的 `max_length` 换成了 `max_new_tokens=1`（`efficiency.py` 的 `build()`）。
- 时间：先用 30 帧的视频预热一次（Triton 在这时编译），再取 `--repeat` 次运行的中位数，每次运行前后都调用 `torch.cuda.synchronize()`。分段时间用 CUDA event 测量：ViT 是 `visual_encoder`，Q-Former 是 `Qformer.bert`，自注意力是 12 层的 `layer.attention.self`，LLM 是 `llm_model`。这些 event 和总时间来自同一组运行。
- 「相对 Dense 加速」= Dense 的时间 ÷ 该方法的时间，分别对全模型、Q-Former 和自注意力三个范围计算。小于 1× 表示比 Dense 慢。
- 峰值显存：`torch.cuda.max_memory_allocated()`，已包含输入视频本身（`input_MiB` 列；1000 帧时为 574 MiB）。
- FLOPs：用 `torch.utils.flop_counter.FlopCounterMode` 额外跑一次统计。它只统计有计算公式的算子（matmul、bmm、baddbmm、conv、SDPA），所以 elementwise、softmax、top-k 等算子不计入。用 mask 屏蔽的稠密计算也按稠密计。它看不到 Triton kernel，所以 FA-QFormer 的 FLOPs 是在它的 PyTorch 路径（`use_triton_kernel=False`）上统计的，两条路径的数学计算相同。10k 和 32k 帧不统计 FLOPs。
- 参数量不含 `image_pe`：它的大小是 max_num_frames × 1408，随帧数增长，而且各方法都一样。

## 机器

gpu-68，NVIDIA GeForce RTX 4090 D 48 GB（`gpu_total_MiB` 48590），驱动 615.71.09，torch 2.5.1+cu124，Python 环境是 `faq_smoke/env/py310`，额外依赖在 `faq_baselines/pdeps`（见 `docs/baselines.md`）。每个方法独占 1 张 GPU。开跑前连续检查两次、间隔 1 分钟，这张卡都是 0 MiB、0% 利用率。

- 主机负载：开跑时 load average 约 62，后来降到约 16。GPU 利用率一直不高（采样到的值在 13–35% 之间），说明这些运行受 kernel launch 和 CPU 限制：每帧只有 32 个查询，每层的计算量都很小。所以绝对时间会受主机负载影响，同一台机器上各方法之间的相对快慢比绝对值更可靠。
- 为什么不在 A100 上测：brief 指定的最大 GPU 是 gpu-67 上的 A100-SXM 64 GB。测试期间那几张卡都有别人的进程，按规则不能共用，所以都在 4090 D 48 GB 上测。论文里 80 GB 的设置无法复现：我们能用到的 GPU 中没有 80 GB 的卡。不过下面的结果显示，32k 帧时所有方法在 48 GB 卡上都没有 OOM。

## 1,000 帧（checklist 2.1）

结果在 `repro/bench/results/efficiency_1k_4090d.csv`，日志在 `repro/bench/results/logs/1k_*.log`，运行脚本是 `repro/bench/results/run1k.sh` 和 `chain_g0.sh`。每个方法取 3 次运行的中位数。

| 方法 | 参数 (M) 全模型 / Q-Former / 注意力 | FLOPs (TFLOP) 全模型 / Q-Former / 注意力 | 峰值显存 (MiB) | ms/帧 | 帧/s | 相对 Dense 加速：全模型 / Q-Former / 注意力 |
|---|---|---|---|---|---|---|
| FA-QFormer | 7,934.4 / 206.9 / 36.11 | 769.8 / 248.6 / 58.8 | 16448 | 100.5 | 9.95 | 0.45× / 0.30× / 0.15× |
| MA-LMM（上游） | 7,913.2 / 185.7 / 21.26 | 696.6 / 175.4 / 27.6 | 16270 | 42.9 | 23.33 | 1.04× / 1.05× / 0.93× |
| Dense | 7,919.5 / 192.1 / 21.26 | 738.4 / 217.1 / 27.3 | 16365 | 44.8 | 22.33 | 1.00× / 1.00× / 1.00× |
| Performer | 7,919.5 / 192.1 / 21.26 | 762.2 / 240.9 / 51.2 | 16364 | 413.4 | 2.42 | 0.11× / 0.06× / 0.03× |
| Longformer | 7,940.8 / 213.3 / 42.52 | 783.9 / 262.7 / 72.9 | 16444 | 76.3 | 13.10 | 0.59× / 0.43× / 0.24× |
| SeerAttention | 7,924.3 / 196.8 / 25.98 | 738.6 / 217.3 / 27.5 | 16385 | 55.0 | 18.17 | 0.81× / 0.69× / 0.48× |
| MMInference | 7,919.5 / 192.1 / 21.26 | 739.1 / 217.8 / 28.0 | 16363 | 58.3 | 17.16 | 0.77× / 0.64× / 0.43× |

| 方法 | 全模型 (s) | ViT (s) | Q-Former (s) | 其中自注意力 (s) | LLM (s) |
|---|---|---|---|---|---|
| FA-QFormer | 100.54 | 19.04 | 77.05 | 63.21 | 0.031 |
| MA-LMM（上游） | 42.87 | 18.45 | 21.86 | 10.22 | 0.030 |
| Dense | 44.78 | 19.01 | 23.04 | 9.54 | 0.030 |
| Performer | 413.42 | 19.44 | 391.06 | 376.98 | 0.030 |
| Longformer | 76.34 | 19.27 | 54.21 | 40.38 | 0.031 |
| SeerAttention | 55.05 | 18.86 | 33.38 | 19.98 | 0.033 |
| MMInference | 58.26 | 19.49 | 35.84 | 22.11 | 0.033 |

### 代码版本

CSV 里 `code_sha` / `bench_sha` 列为 `5dccb23` 的行是在 rebase 前的本地提交上跑的。这个提交里模型代码和 `efficiency.py` 与已推送的 `36f399f` 完全相同。MA-LMM 那一行用了 `max_new_tokens` 的替换，这个替换在 `bf3a6e2` 里才提交，跑的时候已经在副本里。MA-LMM 行的 `code_sha` 是上游提交 ffe9fa9e。Performer 那一行是在 `bf3a6e2` 上重跑的。

### 作废的运行

- `efficiency_1k_4090d_discarded.csv`：Performer 的第一次运行（日志 `logs/1k_performer_overlapped.log`）。它在同一张 GPU 上和一个误启动的 Longformer 进程重叠了约 1.5 分钟，所以作废，并在同一张卡上重跑。作废的这次是 404.6 ms/帧，重跑的是 413.4 ms/帧。
- `logs/1k_upstream_fail_maxlength.log`：上游 MA-LMM 第一次运行时，因 `max_length` 被算成 -41 而报错（原因见上），之后加上替换重跑。

### 怎么读这张表

- **在 1,000 帧时，FA-QFormer 比 Dense 慢**：全模型 0.45×，Q-Former 0.30×，自注意力 0.15×。论文里的加速比在我们的机器上没有复现，下面「加速比」一节有说明。
- 原因在结构上：Q-Former 的自注意力每次只处理一帧的 32 个查询（再加上指令 token），key 是 memory bank 里最多 20 帧的 token 加上当前帧，最多大约九百多个（`docs/smoke_run.md` 里训练时测得的 key 长度是 924）。不管视频有多少帧，注意力的序列长度都被 memory bank 封顶。所以稀疏注意力省下的计算量很少，反而多出了选块、压缩和 kernel launch 的开销。Performer（官方 `performer-pytorch` 没有 CUDA 扩展时的 causal 实现）最慢。
- 峰值显存在各方法之间差别不到 200 MiB（16.3–16.4 GB），主要是 7B LLM 和 ViT 的权重。注意力的中间结果被 memory bank 封顶，与总帧数无关。
- 全模型时间里 LLM 不到 0.04 s：Q-Former 只给 LLM 输出 32 个 token，所以 prefill 很短，主要时间花在逐帧的 ViT 和 Q-Former 上。

## 10,000 帧和 32,000 帧（checklist 2.2）

结果在 `repro/bench/results/efficiency_long_4090d.csv`，日志在 `repro/bench/results/logs/long_*.log`，运行脚本是 `runlong.sh`（GPU 5 跑 FA-QFormer、Dense、SeerAttention、MA-LMM；GPU 0 由 `chain_g0.sh` 接着跑 Longformer、MMInference、Performer）。每种帧数只跑 1 次（`--repeat 1`），不统计 FLOPs。机器和上面相同，所有行的 `code_sha` 都是 `bf3a6e2`（MA-LMM 是上游 ffe9fa9e）。

| 方法 | 帧数 | 状态 | 峰值显存 (MiB) | 全模型 (s) | Q-Former (s) | 自注意力 (s) | ms/帧 | 帧/s | 相对 Dense 加速：全模型 / Q-Former / 注意力 |
|---|---|---|---|---|---|---|---|---|---|
| FA-QFormer | 10000 | ok | 21782 | 988.9 | 760.2 | 622.7 | 98.9 | 10.11 | 0.50× / 0.34× / 0.18× |
| MA-LMM（上游） | 10000 | ok | 21603 | 443.5 | 224.0 | 104.8 | 44.4 | 22.55 | 1.12× / 1.14× / 1.09× |
| Dense | 10000 | ok | 21701 | 494.9 | 255.4 | 114.1 | 49.5 | 20.20 | 1.00× / 1.00× / 1.00× |
| Performer | 10000 | ok | 21698 | 4,258.8 | 4,028.8 | 3,883.5 | 425.9 | 2.35 | 0.12× / 0.06× / 0.03× |
| Longformer | 10000 | ok | 21779 | 818.3 | 577.9 | 434.1 | 81.8 | 12.22 | 0.60× / 0.44× / 0.26× |
| SeerAttention | 10000 | ok | 21719 | 560.5 | 340.1 | 204.1 | 56.0 | 17.84 | 0.88× / 0.75× / 0.56× |
| MMInference | 10000 | ok | 21697 | 575.2 | 354.5 | 217.5 | 57.5 | 17.39 | 0.86× / 0.72× / 0.52× |
| FA-QFormer | 32000 | ok | 34417 | 3,366.5 | 2,592.1 | 2,141.6 | 105.2 | 9.51 | 0.45× / 0.30× / 0.16× |
| MA-LMM（上游） | 32000 | ok | 34237 | 1,452.8 | 732.7 | 346.4 | 45.4 | 22.03 | 1.03× / 1.06× / 0.97× |
| Dense | 32000 | ok | 34334 | 1,500.1 | 774.1 | 334.7 | 46.9 | 21.33 | 1.00× / 1.00× / 1.00× |
| Performer | 32000 | ok | 34332 | 15,542.1 | 14,600.5 | 14,088.8 | 485.7 | 2.06 | 0.10× / 0.05× / 0.02× |
| Longformer | 32000 | ok | 34412 | 2,523.5 | 1,784.1 | 1,331.1 | 78.9 | 12.68 | 0.59× / 0.43× / 0.25× |
| SeerAttention | 32000 | ok | 34354 | 1,842.0 | 1,119.6 | 677.1 | 57.6 | 17.37 | 0.81× / 0.69× / 0.49× |
| MMInference | 32000 | ok | 34332 | 1,938.2 | 1,197.0 | 747.6 | 60.6 | 16.51 | 0.77× / 0.65× / 0.45× |

- **在 48 GB 的卡上，7 个方法在 10k 帧和 32k 帧时都没有 OOM。** 峰值显存在 10k 帧时为 21,603–21,782 MiB，32k 帧时为 34,237–34,417 MiB。各方法之间的差别不到 200 MiB。
- 显存几乎都是固定部分加上输入视频：输入本身在 10k 帧时为 5,742 MiB，32k 帧时为 18,375 MiB（`input_MiB` 列），其余约 16 GB 是权重和逐帧计算的中间结果。注意力的中间结果被 memory bank 封顶，不随总帧数增长。
- 论文里的 Performer 135.8 GB、Longformer 142.3 GB 没有复现：实测 32k 帧时 Performer 为 34,332 MiB，Longformer 为 34,412 MiB。
- 每帧耗时基本不随总帧数变化（FA-QFormer 在 1k / 10k / 32k 帧时分别为 100.5 / 98.9 / 105.2 ms），原因同上。Performer 从 413 ms 升到 486 ms，这几次只跑了 1 次，又受主机负载影响，没有再拆分原因。
- 另一个 worker 在 c3e22b7 里用假样本走评测路径测过 FA-QFormer：32k 帧时 PyTorch max mem 为 35,517 MiB（`docs/paper_revisions.md` 的 Table 5 一节）。那次的输入和调用路径不同，所以和这里的 34,417 MiB 不完全相同，但量级一致。

## 加速比（checklist 2.3）

论文摘要里的 5.7× 和 Table 4 里的 7.7× **没有复现**。论文没有说明这两个数是在哪个范围里测的，所以这里分别给出全模型、Q-Former 和自注意力三个范围相对 Dense 的实测值。

FA-QFormer 相对 Dense 的倍数（Dense 时间 ÷ FA-QFormer 时间）：

| 帧数 | 全模型 | Q-Former | 自注意力 |
|---|---|---|---|
| 1,000 | 0.45× | 0.30× | 0.15× |
| 10,000 | 0.50× | 0.34× | 0.18× |
| 32,000 | 0.45× | 0.30× | 0.16× |

三个范围、三种帧数下，FA-QFormer 都比 Dense 慢。所有稀疏或线性注意力基线（Performer、Longformer、SeerAttention、MMInference）也都比 Dense 慢，原因见「怎么读这张表」：注意力的序列长度被 memory bank 封顶，稀疏化省不下多少计算。只有上游 MA-LMM 比我们的 Dense 快 3–12%。它也是稠密注意力，差别在其余代码（Q-Former 参数量少 6.4 M），不是注意力的算法不同。

## Video-LLaMA

**没有接入，效率表里不放这一行。** 原因如下：

1. 它不是 Q-Former 自注意力的替换，而是另一套结构：先逐帧做 image Q-Former，再用一个 video Q-Former 对所有帧的 token 一起做注意力，没有 memory bank。所以不能用 `qformer_attn_type` 来切换，只能整套搬进来，和其他行不在同一个比较框架里。
2. 它的 video Q-Former 帧位置编码只有 32 个位置（`max_frame_pos=32`）。要跑 1,000 帧以上，就必须扩展或插值位置编码，这本身就是对原方法的修改，测出来的不是 Video-LLaMA 原本的效率。
3. 它依赖自己的一套环境（较旧的 transformers 和它自己的 LLaMA 代码）和权重，需要新建环境、下载权重。在 2 张 GPU、72 小时的限制下，这部分时间要和基线精度抢。

如果以后要补，需要写明位置编码怎么扩展，并把它单独列为「不同结构、只比效率」的一行。

## 基线精度（checklist 5.2）

**没有跑，结果为 `未验证`。** 脚本已经准备好：`repro/baselines/train_breakfast.sh`（`METHOD=<qformer_attn_type>`），配方和 FA-QFormer 的 `run_scripts/breakfast/train.sh` 相同（20 个 epoch、100 帧、memory bank 20、lr 1e-4；GPU 少时用 `ACCUM` 保持有效 batch 为 72）。

不跑的原因是算力不够：

- Breakfast 训练集有 1357 个视频（`code/gpu-67/data/breakfast/annotation/train.json`）。按冒烟训练实测的 15.69 s/步（A100，1 个视频 100 帧，`docs/smoke_run.md`）估算，一个方法训练 20 个 epoch 需要 1357 × 20 × 15.69 s ≈ 118 GPU·h（外推，不含评测）。
- 5 个基线一共约 590 GPU·h。本任务最多同时用 2 张 GPU、总时长 72 小时，也就是最多 144 GPU·h，而且效率测试已经占用了一部分。即使只跑一个方法，用 2 张卡也要约 59 小时，还要先抽取全部 1712 个视频的帧（gpu-67 上还没有 `breakfast_full`），会挤掉其他工作。
- LVU 的规模更大，优先级在 Breakfast 之后，同样没有跑。

如果要跑：先按 `repro/smoke/extract_frames.sh` 的方法抽出 train/val 全部视频的帧，放到 `$D`，然后对每个方法运行 `METHOD=<m> GPUS=0,1 ACCUM=36 bash repro/baselines/train_breakfast.sh`。输出目录 `$B/runs/breakfast_<m>/` 里会有 `command.txt`（命令、SHA、GPU）、训练日志、预测和指标。
