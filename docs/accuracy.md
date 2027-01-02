# 精度复现（2026-12-31 起）

原始日志、checkpoint 和大部分视频都已丢失，这里的每个数字都是重新训练、重新评测得到的新测量，**没有向论文数字对齐**。没有跑出来的格子写「未验证」，并写明原因。论文的修改见 `docs/paper_revisions.md`。

## 怎么跑的

| 项 | 设置 |
|---|---|
| 机器 | gpu-94（`73F3-8x4090-94`），4 张 NVIDIA GeForce RTX 4090 D 48 GB（GPU 2–5），驱动 615.71.09 |
| 单卡机器 | 4 卡排不上时按 owner 的安排用单卡，同一有效 batch（用 accum 补）：gpu-138 的 RTX A6000 48 GB（GPU 1，独占；Pillow 12.3.0，gpu-94 为 12.2.0）；gpu-136（`7443-5x4090-136`）的 RTX 4090 D 48 GB（GPU 1，与另一用户的约 18.7 GB 闲置进程共用，owner 同意；`SHARED_FREE_MIB` 模式只在空闲显存足够时启动，不动别人的进程）。每个结果的 `command.txt` 记录了机器和卡 |
| 环境 | `faq_smoke` 的 conda 环境（torch 2.5.1+cu124，transformers 4.46，见 `docs/environment.md`），权重同 `docs/smoke_run.md` |
| FA-QFormer / Dense | 本仓库 `code/gpu-67`，代码自 `be9fb32` 起未变；`model.qformer_attn_type fa_qformer` 或 `dense`，`use_triton_kernel True` |
| MA-LMM | boheumd/MA-LMM `ffe9fa9`，只改一行使它能在 transformers 4.46 下生成：`blip2_vicuna_instruct.py:472` 的 `max_length=` 改为 `max_new_tokens=`（4.46 把 `inputs_embeds` 也计入 `max_length`，4.28 不会）；另按上游 run_scripts 传 `model.arch blip2_vicuna_instruct`（上游的 `config.py` 和 `train.py` 各给 arch 加一次 `_malmm`，这个选项抵掉第一次；不传会建不出模型，`8dff2cc`） |
| 脚本 | Breakfast：`repro/baselines/train_breakfast.sh`；其余任务：`repro/accuracy/train.sh`；排队与占卡检查：`repro/accuracy/queue.sh`、`guarded.sh`；汇总：`repro/accuracy/summarize.py` |

**与 recipe 的差别**（同一任务里所有方法都一样）：

1. **有效 batch 72**。本仓库的 recipe 是 9 卡 × batch 1 × accum 8 = 72；我们只有 4 卡，用 batch 和 accum 凑回 72（Breakfast：4 × 9 × 2；MSVD-QA：4 × 18 × 1）。MA-LMM 上游的 recipe 是 4 × 16 = 64（Breakfast）或 4 × 32 = 128（QA），这里不用，以保证三个方法训练设置一致。
2. **warmup 按视频数换算**：warmup 只在 epoch 0、按迭代计数。recipe 是 1000 步 × 9 个视频；这里 `WARMUP = 9000 / (卡数 × batch)`，Breakfast 为 250 步。
3. **只用 val 选 epoch**：recipe 把 test 也放进 `valid_splits`，LAVIS 会在 val 和 test 中取最高的那个 epoch，等于用 test 选模型。这里 `valid_splits=['val']`，训练结束后用 val 最好的 checkpoint 在 test 上评一次。Breakfast 的 test 就是 val（同一组 355 个视频，yaml 如此），所以 Breakfast 只有 val。
4. 其余（epoch 数、帧数、memory bank、学习率、beam 5、seed 42）与 `code/gpu-67/run_scripts/<任务>/train*.sh` 相同。
5. **LVU 只训 10 个 epoch（recipe 50），所有 LVU 表格都标「10 epoch，短于 recipe」**。LVU 在 gpu-67 的两张与他人共用的 A100 64 GB 上单卡跑（有效 batch 4 = 1 卡 × batch 4，与 recipe 的 4 卡 × batch 1 相同；warmup 1000 步，同 recipe）。实测 scene 每步（4 个视频）Dense 13 s、FA-QFormer 24 s，50 epoch 要约 55 h 和 100 h，单 scene 就超出 7 天预算的可用卡时。学习率按 10 epoch 的 cosine 走完，不是 50 epoch 中途截断。batch 1 × accum 4 的同等设置更慢（每视频 10–21 s），已停（`gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/failed/lvu_scene_*_bs1`、`*_bs4_e50`，都只到 epoch 0，没有结果）。
6. **MSR-VTT-QA 只训 1 个 epoch（recipe 5），所有 MSR-VTT-QA 表格都标「1 epoch，短于 recipe」**。有效 batch 按本仓库 `run_scripts/msrvtt/train_qa.sh` 的 4 卡 × 32 = 128（不是第 1 条的 72），warmup 按 recipe 的 1000 步 × 128 = 12.8 万个样本换算。训练集 14.9 万题，单卡实测速度（MSVD-QA：A6000 上 FA-QFormer 每样本约 0.46 s，4090 D 上 MA-LMM 约 0.33 s）下 5 epoch 要约 95 h 和 70 h（不含 7.3 万题 test），超出预算；1 epoch 约 19 h 和 14 h。学习率按 1 epoch 走，不是 5 epoch 中途截断。owner 于 2027-01-01 批准这一缩短。

## 结果

### Breakfast（Table 1）

20 epoch，100 帧，memory bank 20，lr 1e-4。指标是 val 上的 top-1（5 个 beam 的第一个等于类名）和 top-5。

| 方法 | 最好 epoch | top-1 | top-5 | 峰值显存（GiB/卡） | s/迭代（每卡 9 个视频） | GPU·h | 运行目录 |
|---|---|---|---|---|---|---|---|
| FA-QFormer | 18（共 0–19） | 92.11 | 99.15 | 37.5 | 16.0 | 19.5（4.89 h × 4 卡） | `repro/accuracy/results/breakfast_fa_qformer/`；checkpoint 在 `gpu-94:/mnt/HDD3_2TB/zechuan/faq_acc/runs/breakfast_fa_qformer` |
| MA-LMM（上游） | 16（共 0–19） | 91.55 | 99.72 | 28.7 | 10.39（单卡 batch 9 × accum 8；共用卡） | 11.9（1 × RTX 4090 D，与他人共用） | `repro/accuracy/results/breakfast_upstream/`；checkpoint 在 `gpu-94:/mnt/HDD3_2TB/zechuan/faq_acc/runs/breakfast_upstream` |
| Dense | 18（共 0–19） | 92.11 | 99.72 | 22.7 | 5.26（单卡 batch 3 × accum 24；共用卡） | 18.0（1 × RTX 4090 D，与他人共用） | `repro/accuracy/results/breakfast_dense/`；checkpoint 在 `gpu-94:/mnt/HDD3_2TB/zechuan/faq_acc/runs/breakfast_dense` |

- FA-QFormer 每个 epoch 的 val top-1：43.38, 67.32, 83.38, 80.28, 84.23, 84.79, 85.63, 85.92, 87.61, 88.73, 88.73, 87.61, 89.86, 91.27, 89.58, 90.14, 90.42, 91.27, 92.11, 92.11（`summary.json`）。
- MA-LMM（上游 ffe9fa9 + `upstream_compat.patch` + `upstream_breakfast_frames.patch`）每个 epoch 的 val top-1：47.04, 72.96, 75.49, 86.48, 84.79, 84.51, 83.10, 89.86, 87.61, 84.79, 90.14, 90.99, 88.73, 90.70, 90.14, 89.86, 91.55, 90.14, 90.42, 90.14。比 FA-QFormer 低 0.56 个点（355 个视频里少对 2 个），在噪声范围内（未做显著性检验）；最后一个 epoch 是 90.14（FA-QFormer 92.11）。单卡 1 × 9 × 8 = 72，与 FA-QFormer 的 4 × 9 × 2 有效 batch 相同；速度来自共用卡，不能当效率数据。
- Dense（`model.qformer_attn_type dense`，代码 `a33615e`）每个 epoch 的 val top-1：47.32, 70.42, 81.97, 85.92, 86.20, 85.07, 85.92, 89.86, 91.83, 88.73, 90.42, 90.42, 90.14, 91.27, 91.83, 91.83, 91.55, 90.99, 92.11, 92.11。与 FA-QFormer 的 92.11 完全相同（355 个视频都对 327 个），最后一个 epoch 也都是 92.11；单卡 1 × 3 × 24 = 72（显存只够 batch 3），与另外两个方法有效 batch 相同。2027-01-02 08:23 到 2027-01-03 02:26，共用卡，速度不作效率数据。
- Breakfast 的 test 就是 val，所以「最好 epoch」是在评测集上挑的，偏乐观；最后一个 epoch（19）也是 92.11，这次没有差别。
- Breakfast 上 MA-LMM 另加 `upstream_breakfast_frames.patch`：抽出的帧比标注的 `frame_length` 少 1–2 帧（如 `P45-cam02-P45_tea` 只有 297 帧），本仓库的数据读取本来就只采到 `frame_length-2`（训练）/ `-3`（评测），上游采到 `frame_length`，第一次运行在 epoch 0 读到不存在的 `frame000298.jpg` 退出；补丁让上游用同样的采样，只改数据读取。两个补丁都在 `repro/accuracy/`。
- 代码 `be9fb32`（`command.txt` 第一行）；脚本之后的提交只动了 `repro/` 和 `docs/`，`code/` 没变。
- 运行时 `guarded.sh` 被替换过一次（换成修过「自己的进程」判断的版本），这个 run 的 `status.txt` 里的 EXIT 行是手写的，依据是 `train.log` 正常结束。

### MSVD-QA（Table 2）

5 epoch，20 帧，memory bank 10，lr 1e-4，有效 batch 72。val（6415 题）选 epoch，再用 val 最好的 checkpoint 在 test（13157 题）上评一次。指标是 5 个 beam 的第一个与答案完全相同的比例（top-1），top-5 是前 5 个里有答案。

| 方法 | 最好 epoch（val） | val top-1 | **test top-1** | test top-5 | 峰值显存（GiB） | s/迭代 | GPU·h | 运行目录 |
|---|---|---|---|---|---|---|---|---|
| FA-QFormer | 3（共 0–4） | 61.23 | **59.03** | 83.73 | 32.8 | 4.19（每步 9 题） | 27.0（1 × RTX A6000，独占） | `repro/accuracy/results/msvd_qa_fa_qformer/`；checkpoint 在 `gpu-138:/mnt/HDD_14TB/zechuan/faq_acc/runs/msvd_qa_fa_qformer` |
| MA-LMM（上游 `ffe9fa9`） | 1（共 0–4） | 61.45 | **60.31** | 84.13 | 20.6 | 1.04（每步 3 题） | 19.4（1 × RTX 4090 D，与他人共用） | `repro/accuracy/results/msvd_qa_upstream/`；checkpoint 在 `gpu-136:~/faq_acc/runs/msvd_qa_upstream` |

- FA-QFormer 每个 epoch 的 val top-1：59.27, 60.41, 60.89, 61.23, 60.94；MA-LMM：59.73, 61.45, 61.18, 60.30, 60.36（`summary.json`）。
- MA-LMM 用上游代码 `ffe9fa9` 加 `upstream_compat.patch`（只有一处：`generate` 的 `max_length` 改成 `max_new_tokens`，因为 transformers 4.46 在用 `inputs_embeds` 时把输入也算进 `max_length`，4.28 不算），启动参数 `model.arch blip2_vicuna_instruct` 与上游 run_scripts 相同（见 `command.txt`），1 × 3 × 24 = 72。
- 两个方法的硬件不同（A6000 与 4090 D），s/迭代和 GPU·h 不能直接比。
- 上游日志没有 `batch_time`，s/迭代是它打印的 `time`（含读数据）；`summarize.py` 已能读两种日志。

### MSR-VTT-QA（Table 2）

**1 epoch，短于 recipe 的 5**（见上文第 6 条，owner 批准）；20 帧，memory bank 10，lr 1e-4，有效 batch 128。只有 1 个 epoch，val 不用来选 epoch，只记录；test 72821 题全部评完。指标同 MSVD-QA。

| 方法 | val top-1 / top-5 | **test top-1** | test top-5 | 峰值显存（GiB） | s/迭代 | GPU·h | 运行目录 |
|---|---|---|---|---|---|---|---|
| FA-QFormer | 训练中 | — | — | — | — | — | — |
| MA-LMM（上游 `ffe9fa9`，**1 epoch**） | 36.39 / 61.65 | **36.79** | 62.76 | 20.1 | 1.0（每步 2 题，共用卡，速度不作效率数据） | 27.4（1 × RTX 4090 D，GPU 1，与他人共用） | `repro/accuracy/results/msrvtt_qa_upstream/`；checkpoint 在 `gpu-136:~/faq_acc/runs/msrvtt_qa_upstream` |

- MA-LMM：1 × 2 × 64 = 128，74537 步/epoch，2027-01-01 20:33 到 2027-01-02 23:54（27.35 h，含 test）；代码与 MSVD-QA 相同（`ffe9fa9` + `upstream_compat.patch`）。

### LVU（Table 3）

**10 epoch，短于 recipe 的 50**（见上文第 5 条）；100 帧，memory bank 20，history 100 s，stride 20，lr 1e-4，有效 batch 4。val 选 epoch，再用 val 最好的 checkpoint 在 test 上评一次。**测试集与论文不同**：视频来自 Condensed Movies 转存，scene 的 test 只有 79 / 82 个视频（见「数据」）。指标是 top-1（5 个 beam 的第一个等于类名）和 top-5。

| 任务 | 方法 | 最好 epoch（val） | val top-1 | **test top-1** | test top-5 | 峰值显存（GiB） | s/迭代（每步 4 个视频） | GPU·h | 运行目录 |
|---|---|---|---|---|---|---|---|---|---|
| scene | FA-QFormer | 6（共 0–9） | 84.35 | **80.19** | 92.92 | 26.1 | 22.9（共用卡） | 24.5（1 × A100 64 GB，与他人共用） | `repro/accuracy/results/lvu_scene_fa_qformer/`；checkpoint 在 `gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/runs/lvu_scene_fa_qformer` |
| scene | Dense | 9（共 0–9） | 80.92 | **82.55** | 94.34 | 23.3 | 15.61（共用卡） | 17.1（1 × A100 64 GB，与他人共用） | `repro/accuracy/results/lvu_scene_dense/`；checkpoint 在 `gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/runs/lvu_scene_dense` |
| scene | MA-LMM | 4（共 0–9；与 epoch 5 并列，取先到的） | 79.77 | **84.91** | 94.81 | 19.4 | 4.82（每步 1 个视频，batch 1 × accum 4；共用卡） | 19.4（1 × RTX 4090 D 48 GB，与他人共用） | `repro/accuracy/results/lvu_scene_upstream/`；checkpoint 在 `gpu-134:/mnt/HDD_6TB/zechuan-faq_acc/runs/lvu_scene_upstream` |
| relationship | FA-QFormer | 6（共 0–9） | 57.28 | **53.85** | 81.32 | 26.1 | 21.08（共用卡） | 6.0（1 × A100 64 GB，与他人共用） | `repro/accuracy/results/lvu_relationship_fa_qformer/`；checkpoint 在 `gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/runs/lvu_relationship_fa_qformer` |
| relationship | MA-LMM | 3（共 0–9） | 59.22 | **56.04** | 97.80 | 19.4 | 13.43（每步 1 个视频，batch 1 × accum 4；共用卡） | 15.5（1 × A6000 48 GB，与他人共用） | `repro/accuracy/results/lvu_relationship_upstream/`；checkpoint 在 `gpu-138:/mnt/HDD_14TB/zechuan/faq_acc/runs/lvu_relationship_upstream` |
| director | MA-LMM | 3（共 0–9） | 63.17 | **62.31** | 86.57 | 22.1 | 6.44（共用卡） | 9.9（1 × A100 64 GB，与他人共用） | `repro/accuracy/results/lvu_director_upstream/`；checkpoint 在 `gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/runs/lvu_director_upstream` |
| writer | MA-LMM | 6（共 0–9） | 81.02 | **74.93** | 95.51 | 22.1 | 6.56（共用卡） | 12.9（1 × A100 64 GB，GPU 4，与他人共用） | `repro/accuracy/results/lvu_writer_upstream/`；checkpoint 在 `gpu-67:/mnt/SSD2_8TB/zechuan/faq_acc/runs/lvu_writer_upstream` |

- FA-QFormer 每个 epoch 的 val top-1：74.05, 75.95, 76.72, 77.48, 83.59, 79.39, 84.35, 82.82, 82.44, 82.44。val（105 个视频）选出的 epoch 6 在 test（79 个视频）上比 Dense 低 2.36 个点；两个集合都很小，差别未做显著性检验。
- Dense 每个 epoch 的 val top-1：74.43, 77.48, 74.05, 77.10, 77.48, 80.53, 77.10, 80.53, 80.53, 80.92。
- scene MA-LMM（上游 ffe9fa9 + `upstream_compat.patch`）每个 epoch 的 val top-1：69.85, 74.81, 77.10, 73.28, 79.77, 79.77, 77.86, 78.63, 78.63, 79.01。val 比 FA-QFormer（84.35）低，test 反而高 4.72 个点（212 段里约多对 10 段），也高于 Dense 2.36 个点；val 和 test 的排序不一致，三者的差别都未做显著性检验。MA-LMM 跑在 4090 D 上，FA-QFormer 和 Dense 跑在 A100 上，有效 batch 都是 4。
- relationship FA-QFormer 每个 epoch 的 val top-1：47.57, 47.57, 46.60, 56.31, 51.46, 44.66, 57.28, 54.37, 54.37, 54.37。
- relationship MA-LMM（上游 boheumd/MA-LMM ffe9fa9 + `upstream_compat.patch`）每个 epoch 的 val top-1：45.63, 57.28, 50.49, 59.22, 54.37, 57.28, 53.40, 54.37, 57.28, 56.31。test 比 FA-QFormer 高 2.19 个点，也就是 91 段里多对 2 段，差别在噪声范围内（未做显著性检验）。两者不在同一种卡上（A6000 / A100），有效 batch 相同（4）。
- director MA-LMM（上游 ffe9fa9 + `upstream_compat.patch`）每个 epoch 的 val top-1：51.41, 46.80, 59.85, 63.17, 59.85, 57.03, 61.13, 58.82, 59.85, 59.34。test 268 段 / 107 个视频。FA-QFormer 的 director 还在跑（约 2027-01-03 11:00），结束后再比较。
- writer MA-LMM（上游 ffe9fa9 + `upstream_compat.patch`）每个 epoch 的 val top-1：73.99, 80.17, 73.35, 72.71, 78.68, 75.05, 81.02, 76.33, 80.60, 80.81。test 379 段 / 155 个视频。val 上下跳动 8 个点，val 选出的 epoch 6 在 test 上比 val 低 6 个点。FA-QFormer 的 writer 还在跑。
- 指标按片段算，不是按视频：每个视频按 history 100 s、stride 20 切成几段，每段是一道题（`test_epochbest.json` 的 `image_id` 形如 `<视频>_<段>`）。scene：val 105 个视频、test 79 个视频 / 212 段；relationship：val 49 个视频 / 103 段，test 41 个视频 / 91 段。relationship 的集合很小，1 段约 1.1 个点。
- 共用卡上另一个任务的负载在运行中变过（每步从约 13 s 变成 20–23 s），s/迭代只能说明这次跑了多久，不是效率数据。

### LongVideoBench（Table 1 列；只评测）

val 1337 题（`lvb_val.json`，无字幕），100 帧，memory bank 20，greedy，最多 32 个新 token，取回答里第一个选项字母（`run_scripts/longvideobench/test.sh`，`qa_longvideobench.yaml`）。LongVideoBench 没有训练集，所以用别的任务训出的 checkpoint 直接评测。

| 模型 | overall | 15 s / 60 s / 600 s / 3600 s 组 | 解析不出选项字母 | 随机猜 | 机器 | 运行目录 |
|---|---|---|---|---|---|---|
| FA-QFormer，MSVD-QA 最好 checkpoint（epoch 3） | **20.72** | 26.46 / 15.70 / 20.87 / 20.21（189 / 172 / 412 / 564 题） | 749 / 1337 | 21.33 | gpu-94 RTX 4090 D（GPU 4，独占），3.7 h | `repro/accuracy/results/lvb_msvdqa_fa_qformer/` |
| FA-QFormer 零样本（不加载 checkpoint） | **22.51** | 20.11 / 25.00 / 19.90 / 24.47（同上） | 515 / 1337 | 21.33 | gpu-94 RTX 4090 D（GPU 4，独占），3.6 h | `repro/accuracy/results/lvb_zeroshot_fa_qformer/` |

- **结果与随机猜持平**：随机猜的期望是每题 1 / 选项数的平均（983 题 5 个选项、353 题 4 个、1 题 3 个），为 21.33%。56% 的回答是开放式描述（MSVD-QA 训练的是开放式短答案，没有学过按字母作答），按评分规则算错。这个数不能说明长视频能力，只说明这个 checkpoint 不会做选择题格式。
- checkpoint 从 gpu-138 经内网传到 gpu-94，sha256 两端一致（`checkpoint_sha256.txt`）。`test.sh` 在这次评测前改为 `python -m torch.distributed.run`（`4e5fcb8`，拷贝过的环境里 `torchrun` 的 shebang 失效），参数没有变。
- 零样本从 InstructBLIP 权重起（`config.yaml`：`load_finetuned: false`），FA-QFormer 的稀疏注意力参数没有训练过。22.51 比随机猜高 1.2 个点，约等于 1 个标准误（√(0.21 × 0.79 / 1337) ≈ 1.1 个点），也算随机水平；解析不出选项字母的回答少一些（39%，MSVD-QA checkpoint 是 56%）。各问题类别的数在 `val_epoch0_metrics.json`。

### 进行中（2027-01-02 15:00 CST）

速度都来自共用卡（gpu-67/138/134 上都有他人任务或高占用），只用来估计完成时间，不是效率数据。

| 任务 | 方法 | 机器 / 卡 | 设置 | 进度 | 预计 |
|---|---|---|---|---|---|
| MSR-VTT-QA | FA-QFormer | gpu-94 4090 D（GPU 4，接在 LongVideoBench 零样本后，共用；`jobs94_g4.txt`） | 1 × 4 × 32 = 128，WARMUP 32000，**1 epoch（短于 recipe）** | 训练中：2027-01-02 11:04 开始，37268 步，约 2.7 s/步，峰值 26 GB（原排在 gpu-138 GPU 1，MSVD-QA 结束 2 分钟后另一用户在那里起了 vLLM，等了 6 h 后改排到这里） | 约 2027-01-03 16:00，再加 7.3 万题 test |
| ActivityNet-QA | FA-QFormer | gpu-67 A100（GPU 3，共用） | 1 × 8 × 16 = 128，5 epoch | epoch 1 | 约 2027-01-03 夜 |
| ActivityNet-QA | MA-LMM | gpu-136 4090 D（GPU 1，共用） | 1 × 2 × 64 = 128，5 epoch | 训练中：2027-01-02 23:55 开始 | 约 25 h 以上 |
| LVU director / year | FA-QFormer | gpu-67 A100（GPU 5 / GPU 6，共用） | 1 × 4 × 1 = 4，10 epoch | 401 / 415 步/epoch，约 31 s/步 | 约 2027-01-03 11:00 |
| LVU writer | FA-QFormer | gpu-67 A100（GPU 2，共用） | 1 × 2 × 2 = 4（显存只够 batch 2），10 epoch | 约 16 s/步，1042 步/epoch | 约 2027-01-04 02:00 |
| LVU way_speaking | FA-QFormer | gpu-67 A100（GPU 0，共用；原排在 GPU 2 的 writer 后面，2027-01-02 13:30 挪过来） | 1 × 4 × 1 = 4，10 epoch | 515 步/epoch，约 30 s/步（共用卡） | 约 2027-01-04 白天 |
| LVU way_speaking | MA-LMM | gpu-67 A100（GPU 1，director MA-LMM 结束后空出，随即被他人占到 58 GB；等空闲 ≥ 26 GB 才启动，每 15 min 查一次） | 1 × 4 × 1 = 4，10 epoch | 排队 | 启动后约 13 h |
| LVU relationship → year | MA-LMM | gpu-138 A6000（GPU 3，与他人的 kvcompress 任务共用） | 1 × 1 × 4 = 4，10 epoch | relationship 完成（test 56.04）；year 17:03 开始 | year 约 2.5 天 |
| LVU genre | 两个方法 | — | — | 没有排：2714 个训练视频，按现在共用卡的速度 10 epoch 要 4 天以上 | — |
| Breakfast | MA-LMM → 消融 a5_GS、a7、k2、w16 | gpu-94 4090 D（GPU 5，开始时空闲；`jobs94_g5.txt`） | 1 × 9 × 8 = 72，WARMUP 1000（4 卡等了 38 h 一直凑不齐，改成单卡） | MA-LMM 完成（91.55，2027-01-02 20:27）；a5_GS 20:28 开始 | 之后 4 行消融各 5 epoch，约 2027-01-03 14:00 |
| Breakfast | 消融 a6_LS、a8、k8、w64（Dense 已完成，92.11，2027-01-03 02:26） | gpu-94 4090 D（GPU 3，与他人一个 8–11 GB 的进程共用；`jobs94_g3.txt`） | 1 × 3 × 24 = 72，每行 5 epoch | a6_LS 2027-01-03 02:27 开始 | 约 2027-01-03 晚上 |
| Breakfast | 消融 full、dense、a1_G、a2_L、a3_S、a4_GL、ld4、ld16 | gpu-94 4090 D（GPU 2，2027-01-02 10:18 空出后启动；`jobs94_g2.txt`） | 1 × 9 × 8 = 72，WARMUP 1000，每行 5 epoch（短于 recipe 的 20） | full 完成（val 87.61，4.9 h）；每行约 5 h（每个 epoch 的 val 要 12 min） | 约 2027-01-04 02:00 |

| MSVD caption | FA-QFormer | gpu-134 4090 D（GPU 7，开始时空闲，他人的短任务会来共用） | **短 schedule**：1 × 4 × 32 = 128，200 步 | 2027-01-02 14:39 开始，约 10 s/微步（6400 微步） | 约 2027-01-03 09:00，再加 test 约 0.5 h |
| MSVD caption | MA-LMM | gpu-134 4090 D（GPU 4；owner 给的上限 23 GB；同卡有他人约 10–17 GB 的进程） | **短 schedule**：1 × **1 × 128** = 128，200 步（与 FA-QFormer 的 1 × 4 × 32 同样 200 个优化步、有效 batch 128、同样的 warmup 和 cosine） | 2027-01-02 2027-01-03 00:32 重新开始（第 5 次启动，见下），约 3.5 s/微步（25,600 微步），nvidia-smi 21.3 GB | 约 2027-01-04 01:30，再加 test |
| MSR-VTT caption | 两个方法 | gpu-67 A100（GPU 5 / 6，LVU director / year FA-QFormer 结束后；帧正从 gpu-94 拷过去） | **短 schedule**：1 × 4 × 32 = 128，200 步 | 排队 | 约 2027-01-04 白天 |
| YouCook2 caption（**partial videos (train 1115/1182, val 395/414)**，转存视频） | FA-QFormer / MA-LMM | gpu-94 4090 D（FA-QFormer：GPU 5，接在 Table 6/7 的 a7、k2、w16 后；MA-LMM：GPU 4，接在 MSR-VTT-QA FA-QFormer 后；共用） | **短 schedule**：1 × 4 × 32 = 128，200 步，两个方法相同；评 val（3047 个片段，recipe 也评 val，test 没有字幕） | 排队（代码 `9fff34a`；MA-LMM 用 `ffe9fa9` + compat / breakfast_frames / runner_iter 三个补丁，YouCook2 的数据读取、recipe、val 参考字幕两边逐字节相同） | FA-QFormer 约 18 h，MA-LMM 约 8 h，再加 eval |

### 字幕：短 schedule（owner 2027-01-02 14:00 批准）

**原 recipe 做不完。** 在 gpu-134 GPU 4 上各试了 50 步（recipe 80 帧、memory bank 40、有效 batch 128）：
- FA-QFormer batch 1 × accum 128：峰值 21.3 GB，约 11.4 s/步，日志估计一个 epoch 6 天 8 小时（主线程 CPU 约 94%，GPU 11–19%）；batch 2 在该卡上 OOM。
- MA-LMM batch 2 × accum 64：峰值 21.4 GB，约 5.2 s/步，一个 epoch 约 37 h。

两次试跑的日志在 gpu-134 `/mnt/HDD_6TB/zechuan-faq_acc/failed/`。

**短 schedule（所有字幕结果都标「短 schedule」）。** 脚本 [repro/accuracy/caption_short.sh](../repro/accuracy/caption_short.sh)。两个方法在同一个数据集上用完全相同的设置：

| | 原 recipe（`run_scripts/<msvd,msrvtt>/train*.sh`） | 短 schedule |
|---|---|---|
| 有效 batch | 128 | 128（每卡 batch × accum 可以不同，乘积相同） |
| 长度 | 10 epoch：MSVD 3,810 步（48,774 条），MSR-VTT 约 10,177 步（130,260 条） | **200 个优化步**（25,600 条）：MSVD 0.52 epoch，MSR-VTT 0.20 epoch |
| LR | 1e-5，按 epoch 的 cosine，10 段 | 1e-5，同一个 cosine 压到 200 步：`runner_iter` 分 10 个 inner epoch，每段 20 步 |
| warmup | 9000 条（epoch 0） | 512 条 = 4 步（9000 × 200/3810 ≈ 472，向上取整到整步） |
| 选模型 | val 选 epoch | 不用 val，取最后一步的权重 |
| 测试 | test split，CIDEr、BLEU-4、METEOR（pycocoevalcap） | 同左，只测一次，单独的 eval-only 进程加载最后的 checkpoint |

为什么是 200 步：在空闲 4090 D 上实测，batch 4 时 FA-QFormer 约 10 s/微步（2.5 s/条，峰值 34 GB），MA-LMM 约 4.5 s/微步（1.1 s/条，峰值 27 GB）。200 步时 FA-QFormer 独占一张卡约 18 h，MA-LMM 约 8 h。卡要与他人共用，可能慢一倍，也要在剩下约 4.5 天里做完 MSVD、MSR-VTT 两个数据集的 4 个训练和 test。

**MSR-VTT 的 test。** 注释里每个视频有 20 条（test 59,800 条、2,990 个视频），eval 会对每一条都生成一次。评分用 cache_root 里 `coco_gt` 的全部参考句，并按 image_id 对预测去重（`lavis/tasks/captioning.py`），所以每个视频只留一条（[repro/accuracy/dedup_caption_eval.py](../repro/accuracy/dedup_caption_eval.py)）得到的分数相同，生成量是 1/20。去重后的 `cap_test.json` sha256 `9b7dbed2…828a7`。MSVD 的 test 注释本来就是每个视频一条（670）。

**为此修的代码（不改模型）。** fork 和上游的 `lavis/runners/runner_iter.py` 是同一个文件，有两个问题（上游 clone 用 [repro/accuracy/upstream_runner_iter.patch](../repro/accuracy/upstream_runner_iter.patch)）：
- `resume_ckpt_path` 默认是 `checkpoint_latest.pth`，新的 run 没有这个文件，会报 `checkpoint url or path is invalid`。现在文件不存在就不恢复，`runner_base` 也这样判断。
- 每个 inner epoch 存完整的 state_dict，连同冻结的 ViT 和 LLM，一个 17.7 GB。现在和 `runner_base` 一样只存要训练的参数（2.5 GB），加载时 `strict=False`。
- fork 的 `evaluate()` 只看 `valid_splits`，上游看 `test_splits`，所以 eval-only 时 fork 用 `valid_splits ['test']`，上游用 `test_splits ['test']`。两边都只在 test 上评一次。

冒烟测试（gpu-134 GPU 7，MSVD，8 个微步再 eval-only 评 val 100 条）：两个方法都能训练、存 checkpoint、重新加载（日志里有 `load checkpoint from …checkpoint_8.pth`）、评分，val CIDEr 0.926（FA-QFormer）、0.757（MA-LMM）。这只说明流程能跑通，不是结果。

**YouCook2**：还是没有视频（YouTube 拦了）。HF 转存 `nguyenminh04/youcook2-videos` + `lccshunli/youcook2-videos-only` 有 train 1115/1182、val 395/414。owner 只批准过 ActivityNet 的转存，所以没有下载，等 owner 决定。

两个 MSVD-QA 的训练 loss 尺度相差很大（上游 MA-LMM epoch 0 平均 0.032，FA-QFormer 0.835），原因未查（未验证）；val top-1 的数量级一致。

## 数据

| 数据集 | 来源 | 大小 | 校验 | 缺失 |
|---|---|---|---|---|
| Breakfast | Google Drive `1jgSoof1AatiDRpGY091qd4TEKF-BUt6I`（`BreakfastII_15fps_qvga_sync.tar.gz`） | 3,930,212,562 B | sha256 `6d1cf94c…0a420` | 0 / 1712（train 1357，val 355） |
| MSVD | https://www.cs.utexas.edu/users/ml/clamp/videoDescription/YouTubeClips.tar | 1,856,460,800 B（与 ETag、Content-Length 一致） | sha256 `7a52565d3c0ccd251d2ecb03beac021d00316e96a41932a61ff441393044fb7a`（官方未提供，下载后自算） | 0 / 1970；4 个视频抽出的帧数与标注差 1 帧，标注按实际帧数重写 |
| MSR-VTT | https://www.robots.ox.ac.uk/~maxbain/frozen-in-time/data/MSRVTT.zip | 6,552,768,292 B | sha256 `d8b3a79aee9891edcf9cf36f24b88dfcba596bac25b353e12460de41840c1894`（自算） | 0 / 10000（zip 里多一个非视频条目 `images`，抽帧失败，无影响）；标注 6 个文件全部保留 |
| LongVideoBench | HF `longvideobench/LongVideoBench`（官方 huggingface.co，owner 的 token，只在 CloudLab 上用） | 33 个文件，161,565,496,814 B | 每个文件的 sha256 和大小都与 HF API 的 `lfs.oid` / `size` 一致；到 gpu-94 后再 `sha256sum -c` 全部 OK | 0 / 753 个 val 视频（1337 题），1 fps 抽帧 |
| HourVideo 标注 | HF `HourVideo/HourVideo`（同上） | 1016 个文件，140,976,898 B | 同上，全部一致 | 视频需要 Ego4D 许可，未下载 |
| LVU | YouTube 被拦（见下一行），改用 HF 上的 Condensed Movies 转存 `FYQ12138/condensed-movies`（revision `77e0d3b`，16 个 tar，246 GB，30,450 个 MovieClips 片段，以 YouTube id 命名），缺的再从 `EQ4You/movieclips` 的 zip 里按成员取（HTTP Range）；都是公开、无需登录的仓库，不用 token | 7,952 个 mp4，60 GB（7,835 + 117） | 16 个 tar 的 sha256 与 HF API 的 `lfs.oid` 一致（`repro/accuracy/results/lvu_data/hf_tars_sha256.txt`）；每个 mp4 在 CloudLab 上算 sha256，到 gpu-67 后 `sha256sum -c` 全部 OK；抽查片段 360p、23.976 fps、135–209 s，是完整片段 | 按视频：train 191/6012，val 28/1400，test 43/1297 缺（`missing_ids.json`）；按任务见 `per_task_counts.json`，例如 scene 508/515、105/108、79/82。**测试集与论文不同**（少 43 个视频，且是转存文件而非原 YouTube 下载），所有 LVU 表格都要注明 |
| ActivityNet-QA | HF 第三方转存 `shajiayu1/Activitynet`（train/val 5000）+ `YimuWang/ActivityNet`（test 800，其中 145 个替换了最初的 YouTube 副本），owner 同意；没有用 YouTube 副本 | 5800 个视频，约 145 GB；帧 6.72 M 张，164 GB（CloudLab；gpu-136 重抽、gpu-67 拷贝，帧数逐个一致） | 128 段 sha256 全部与 HF API 一致，见 `docs/datasets_new.md` §7 | 对官方划分（MILVLG/activitynet-qa @ 2cf80ae）train 0/3200、val 0/1800、test 0/800 缺。**视频来自转存**，结果要注明 |
| YouCook2 | YouTube 被拦后改用 HF 公开转存 `nguyenminh04/youcook2-videos` + `lccshunli/youcook2-videos-only`（owner 2027-01-02 22:30 批准，不带 token） | train 1115/1182、val 395/414 个视频，sha256 全部核对，帧已抽好（gpu-94），见 `docs/datasets_new.md` 第 8 节；早先 YouTube 路线（`yt2.sh`）2027-01-01 已停 | — | CloudLab 的 IP 在 942 个 ActivityNet 视频后被 YouTube 要求「confirm you're not a bot」，`yt2.sh` 每批遇到就停 2 小时，仍被拦。替代来源：ActivityNet-QA test 796/796 在 HF `lmms-eval/ActivityNetQA`；train/val 只在官方需填申请表的 ActivityNet 全量转存里（`shajiayu1/Activitynet` v1-3_train_val），等 owner 决定，未下载。YouCook2 后来从这两个 HF 转存取到（见第二列） |

传输路径：CloudLab 下载 → 临时 HTTP（随机路径，只放数据集文件）→ gpu-67 → 局域网 rsync → gpu-94；每一跳之后都对 sha256。gpu-94 直连 CloudLab 只有约 50 KB/s。

- **MSVD caption MA-LMM 的显存（owner 2027-01-02 22:30 要求压回 23 GB 以下）**：batch 2 × accum 64 时 PyTorch 实际分配的峰值是 21–23 GB，但 nvidia-smi 显示进程占 31 GB（默认分配器）或 24.4 GB 且还在涨（`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）；batch 1 × accum 128 时分配峰值 19.3 GB，nvidia-smi 仍是 26.0 GB，多出来的是分配器缓存。最后用 batch 1 × accum 128，并用 `repro/accuracy/memcap/sitecustomize.py`（`PDEPS=<该目录> FAQ_CUDA_MEM_MIB=21500`，只在 `train.py` 进程里调用 `torch.cuda.set_per_process_memory_fraction`，不设这个变量时什么也不做）把分配器限制在 21,500 MiB，现在 nvidia-smi 21.3 GB。优化步数（200）、有效 batch（128）、warmup（512 个视频）、学习率曲线都与 FA-QFormer 相同，只是每个微步的 batch 变小，代价是训练时间从约 13 h 变成约 25 h。前三次启动（20:49 默认分配器、20:56 expandable segments、22:23 batch 1 无上限）都在第一个 checkpoint 之前停掉，没有结果，目录留在 `gpu-134:/mnt/HDD_6TB/zechuan-faq_acc/failed_cap_short_msvd_upstream_*`。第 4 次启动（22:33，就是上面的设置）跑到第 1950 / 2560 个微步（还没到第一个 checkpoint）时，DataLoader 的 worker 因 Bus error 退出（PyTorch 提示共享内存不够）；几分钟后查 `/dev/shm` 还有 232 GB 空闲，推测是同机其他用户短时间占满了共享内存（未验证）。2027-01-03 00:32 用同样设置重启了一次（目录 `failed_cap_short_msvd_upstream_shmbus`）；如果再出现，就不再重试，报给 owner。
