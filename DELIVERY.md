# 复现清单交付总表

逐条对应复现清单 1–7。每条写明状态、交付物在哪里，以及对应不上的原因。代码行号以 `93fbbdf` 为准。`run_scripts/`、`lavis/` 开头的路径都在 `code/gpu-67/` 下。

论文原文已找到，在 owner 的 Overleaf 里，不放进本仓库。它和代码逐条核对的结果见 [docs/paper_revisions.md](docs/paper_revisions.md)。注意：这一版论文把数据集表注释掉了，编译后的表号比清单小 1；本表沿用清单的表号。

状态：

- ✅ 已交付
- ⏳ 在跑或排队，完成后补进本表
- ⚠ 对应不上：已实测，但结果或设定和论文不同，需要按实测改论文（改稿见 [docs/paper_revisions.md](docs/paper_revisions.md)）
- ❌ 交不出：缺数据、许可或作者材料，需要作者提供，或书面确认从论文里删掉

## 1. 配环境与代码确认

| 条目 | 状态 | 交付物 | 说明 |
|---|---|---|---|
| 1.1 带完整 .git 的仓库和环境文件 | ✅ / ⚠ | 本仓库（public，带完整历史）；[repro/smoke/pip_freeze_gpu67.txt](repro/smoke/pip_freeze_gpu67.txt)；[docs/environment.md](docs/environment.md) | ⚠ 原作者的环境 `test1` 在 gpu-67 和 gpu-138 上都已不存在，也没有它的 freeze。这里交的是重建的环境（Python 3.10.22、torch 2.5.1+cu124、triton 3.1.0），只有 pip freeze，没有 env.yml |
| 1.2 各模块在 forward() 里的位置 | ✅ | 见下面的行号表 | 实际跑的是 `SparseAttention`，不是默认的 PyTorch Attention：`Qformer.py:51` 导入，`Qformer.py:496-514` 构造（`qformer_attn_type` 默认为 `fa_qformer`）。⚠ Triton kernel 只用在 Selected 一路；Compressed 和 Sliding Window 两路是 PyTorch 实现 |
| 1.3 forward + backward 测试与命令 | ✅ | CPU 单元测试：`python3 repro/tests/test_sparse_attention.py -v`，最近一次在 CloudLab 上 33 项通过，其中 Triton 的 5 项跳过。Triton 对照：同一测试装了 triton 后跑 27 项通过，A6000 上的 5 项 GPU 对照也通过。GPU 训练：[repro/smoke/smoke.sh](repro/smoke/smoke.sh) | 命令和输出见 [docs/fixes.md](docs/fixes.md) 的“验证”一节和 [docs/smoke_run.md](docs/smoke_run.md)。每一步调用 1200 次 kernel，记录在 [repro/smoke/profile_gpu138.txt](repro/smoke/profile_gpu138.txt) |

1.2 的行号，文件为 `code/gpu-67/lavis/models/blip2_models/my_nsa.py`：

| 模块 | 定义 | forward 中 |
|---|---|---|
| Compressed（压缩块 + MLP） | 113-141、215-225 | 316-333 |
| Selected：打分 MLP（2 层，Linear-ReLU-Linear-Sigmoid） | 180-185 | 239-244（在 `select_blocks` 里） |
| Selected：Gumbel-Softmax（可学习温度和打分缩放） | 188-191 | 259-269 |
| Selected：调用 Triton kernel | 157-166（导入 `triton_native_sparse_attention.py`） | 343-349；条件不满足时走 PyTorch 路径，在 350-365 |
| Sliding Window | 100-111 | 367-376 |
| Learnable Gate（每个头一个 MLP） | 197-205 | 378-389 |

## 2. 显存与速度（摘要、Table 2、4、5）

总说明见 [docs/efficiency.md](docs/efficiency.md)。脚本是 [repro/bench/efficiency.py](repro/bench/efficiency.py)，CSV 在 [repro/bench/results/](repro/bench/results/)，CSV 里记了命令、GPU、驱动版本和代码 SHA。

| 条目 | 状态 | 结果 | 说明 |
|---|---|---|---|
| 2.1 1,000 帧，8 个方法 | ✅ 7 个 / ⚠ | 参数量、FLOPs、峰值显存、ms/帧、帧/s、相对 Dense 加速，在 `efficiency_1k_4090d.csv` | ⚠ Video-LLaMA 没有接入：它的结构不同，帧位置编码只有 32 个，原因见 efficiency.md。⚠ 参数量实测 7.93B，不是 7.6B。⚠ FA-QFormer（论文里的 FASMM）比 Dense 慢，为 0.45×。pre-fill 时间算在全模型时间里，LLM 部分不到 0.04 s |
| 2.2 10k 和 32k 帧 | ✅ / ⚠ | `efficiency_long_4090d.csv`；单张 RTX 4090 D 48 GB | 7 个方法都没有 OOM：10k 帧峰值约 21.7 GB，32k 帧约 34.4 GB。⚠ 和论文矛盾：论文写 Performer 135.8 GB、Longformer 142.3 GB。我们没有 80 GB 的卡 |
| 2.3 测的范围，以及 5.7×、7.7× 的脚本 | ⚠ | 全模型、Q-Former、自注意力三个范围都测了：0.45–0.50×、0.30–0.34×、0.15–0.18× | 测的是完整模型（7.93B），也单独给出了 Q-Former 和注意力两个范围。5.7× 和 7.7× 三个范围都没有复现，原仓库里也找不到能产生这两个数的脚本：原来的 `--profile` 不写出任何结果。改稿见 paper_revisions.md 的“加速比”一节 |

## 3. 长视频主实验（Table 2、3、5）

| 条目 | 状态 | 交付物 | 说明 |
|---|---|---|---|
| 3.1 LVU 7 个子任务，MA-LMM 和 FASMM | ⏳ / ⚠ | 训练脚本 [repro/accuracy/train.sh](repro/accuracy/train.sh)；进度和结果在 [docs/accuracy.md](docs/accuracy.md) | scene 一项正在跑：FA-QFormer 和 Dense 在 gpu-67 上单卡跑，预计 2027-01-02 清晨结束。MA-LMM 和另外 6 个子任务还没排上，约 200 GPU·h。⚠ owner 同意每个任务只训 10 个 epoch（recipe 是 50），表里会注明。⚠ YouTube 拦了下载，视频改用 HF 上的 Condensed Movies 转存；测试集 1297 个视频缺 43 个，和论文的测试集不完全相同 |
| 3.2 HourVideo，Table 2 和 Table 5 | ✅ 代码 / ❌ 结果 | 抽帧和数据准备：[code/gpu-67/data/prepare_mcq.py](code/gpu-67/data/prepare_mcq.py)、`run_scripts/hourvideo/test.sh`；划分说明在 [docs/datasets_new.md](docs/datasets_new.md) | 用的是 dev 集：50 个视频、1182 道题，带图片选项的题已去掉；test 集没有公开答案。❌ 视频要 Ego4D 许可，需要 owner 本人填表并签字。即使有了视频，评测也要约 380 GPU·h（10k 帧）或约 1160 GPU·h（32k 帧）。⚠ 超过 120 帧时 `image_pe` 用零行插值，所以只能是 zero-shot 结果；也没有问答 checkpoint |
| 3.3 ActivityNet-QA 全量 | ⏳ | 数据来源、版本和哈希在 [docs/datasets_new.md](docs/datasets_new.md) 第 7 节 | 官方划分的 5800 个视频都到了，一个不缺，全部来自 HF 转存（owner 同意）；帧已拷到 gpu-136 和 gpu-67，两边核对一致。按 recipe 训 5 个 epoch：FA-QFormer 约 2027-01-02 02:00 开始，约 30 h；MA-LMM 2027-01-02 23:55 在 gpu-136 开始 |

## 4. 消融（Table 6、7、9，附录 B.2）

| 条目 | 状态 | 交付物 | 说明 |
|---|---|---|---|
| 4.1 Table 6，10 组 | ⏳ / ⚠ | [repro/accuracy/ablation.sh](repro/accuracy/ablation.sh) 按名字定义了全部 10 组（Dense、A1–A8、完整模型），开关在 `my_nsa.py:70-71`（`pathways`、`fixed_gates`）。同一脚本记录精度、显存和速度（[repro/accuracy/summarize.py](repro/accuracy/summarize.py)） | 已在排队。⚠ 换成在 Breakfast 上跑：论文写的是 LVU，但 LVU 要等到第 4 位才跑。⚠ 每组只跑 5 个 epoch（正式实验是 20 个），表里会注明 |
| 4.2 Table 7，“7 组” | ⏳ / ⚠ | 同上，按代码默认值重新设计了 9 组：(l,d) ∈ {(4,4),(8,8),(16,16)}，(k,块大小) ∈ {(2,16),(4,16),(8,16)}，w ∈ {16,32,64} | ⚠ 论文里的取值（l=32–128，w=256–1024）和代码对不上：Q-Former 每次注意力的 key 最多约 924 个，w=1024 已经比整个序列还长。清单写“7 组”，论文 Table 7 实际有 9 行（3 条路径各 3 组）。这些配置在完整模型上显存够不够还没验证 |
| 4.3 统一默认配置 | ✅ | 代码值 w=32、l=8、d=8、k=4、块大小 16（`Qformer.py:508-512`），memory bank 20，100 帧 | Table 9 和 B.2 已按代码值改写，删掉了 w_v 和 d_v，见 paper_revisions.md 的 Table 9 和 B.2 两节 |

## 5. 通用视频 QA、字幕生成和基线代码（Table 2、3）

| 条目 | 状态 | 交付物 | 说明 |
|---|---|---|---|
| 5.1 MSVD-QA、MSR-VTT-QA（准确率），MSVD、MSR-VTT 字幕（CIDEr） | ✅ 1 项 / ⏳ | 结果在 [docs/accuracy.md](docs/accuracy.md) | MSVD-QA：MA-LMM 的 test top-1 **60.31**（按 val 选的 epoch 1），FA-QFormer **59.03**。MSR-VTT-QA（1 epoch）：MA-LMM test top-1 **36.79**，FA-QFormer 在跑。⚠ owner 同意 MSR-VTT-QA 只训 1 个 epoch（recipe 是 5），表里会注明。字幕（CIDEr）：⚠ **短 schedule**（owner 2027-01-02 批准）：两个方法都训 200 个优化步（有效 batch 128，recipe 是 10 epoch，MSVD 3,810 步），设置见 accuracy.md「字幕：短 schedule」，MSVD 在跑，MSR-VTT 排队 |
| 5.2 自跑基线的代码和日志，引用分数的出处表 | ✅ 代码 / ⏳ 精度日志 | 代码：`code/gpu-67/lavis/models/blip2_models/qformer_baselines.py`、[docs/baselines.md](docs/baselines.md)，测试 `repro/tests/test_qformer_baselines.py`（10 项通过）。效率日志在 `repro/bench/results/logs/`。出处表：[docs/baseline_sources.md](docs/baseline_sources.md) | Breakfast 上的 Dense 在队列第 1 位，其余 4 个基线在第 8 位。全部 5 个基线约需 590 GPU·h，到时间限制前可能跑不完，跑不完的写“未验证” |

## 6. 门控统计和图（Table 8、Figure 2、3、5）

对照论文原文后的结论：这几项论文里只有成品，没有数据，也没有画图脚本。owner 已同意重做 Table 8：按事先登记的公开规则给 LVU val 视频分类，再用真实 checkpoint 统计门控权重；Figure 2(a)、3、5 也用真实运行重画。脚本和运行命令见 [docs/analysis.md](docs/analysis.md)，**数字都要等 GPU 上的 checkpoint，在那之前一律是「未验证」**。

| 条目 | 论文里是什么 | 状态 | 说明 |
|---|---|---|---|
| 6.1 Table 8 | 五类视频（Action-heavy、Dialog-heavy、Scene-transition、Static-scene、Mixed-content）在三条路径上的平均门控权重，再加一行平均。每行加起来是 100%，平均行也算得对 | ✅ 脚本 / ⏳ 结果 | 论文没写五类视频从哪个数据集来、怎么分类，改为重做。分类：[repro/analysis/classify_videos.py](repro/analysis/classify_videos.py)，按运动量、镜头切换率和语音占比分类，规则事先登记在 [classification_rules.json](repro/analysis/classification_rules.json)（阈值为 LVU val 上的 P75/P25）。门控统计：[repro/analysis/gate_stats.py](repro/analysis/gate_stats.py)，在每层 `gate_mlps` 上挂 hook，读出 `gate_weights`（`my_nsa.py:384`），按视频、路径取平均，输出 Table 8 格式的表。CPU 测试 `repro/tests/test_analysis.py` 通过。⏳ LVU 视频已在 gpu-67，分类还没跑；LVU scene 的 FA-QFormer checkpoint 预计 2027-01-02 清晨训完。⚠ 论文的规律不一定能复现；复现不出来时，第 540 行对 Table 8 的解读要按实测重写。列对应已按论文第 3.1 节核对：cmp = Global、slc = Salient、win = Local |
| 6.2 Figure 2(a) | `figure_a.png`：基线模型在 1、10、30、50、70、100 分钟长的视频上的平均准确率，从约 93% 降到约 51%。没写数据集和模型 | ✅ 脚本 / ⏳ 结果 | 只有 PNG，没有数据，也不知道用的是哪个数据集。换成 LongVideoBench 按时长分组（15 s、60 s、600 s、3600 s）的准确率：[repro/analysis/fig_duration_accuracy.py](repro/analysis/fig_duration_accuracy.py) 读取评测的 `*_metrics.json`。分组准确率已由选择题评分器 `mcq_metrics` 算出，评分器不用改。要等 LongVideoBench 评测跑完 |
| 6.2 Figure 2(b) | `figure_c.png`：标准注意力和优化后注意力的归一化柱状图。准确率 80→88，显存 100→12.5，计算时间 100→60 | ⚠ | 都是整数，像是示意图；而且和论文自己的 Table 4 也对不上，Table 4 里的延迟比是 13%。按实测重画会得到相反的结论：FA-QFormer 的显存和 Dense 差不多，时间是 Dense 的约 2.2 倍（`docs/efficiency.md`）。建议删掉，或者用实测值重画 |
| 6.2 Figure 3 | `att_map_visualization.pdf`：三张 32 个 query × 256、256、512 个 key 的注意力热图，看起来是 Q-Former 的 32 个查询 | ✅ 脚本 / ⏳ 结果 | 这个 PDF 是用 WPS 演示从截图拼出来的（PDF 元数据显示 2025-11-13 创建），没有原始数据。[repro/analysis/attn_maps.py](repro/analysis/attn_maps.py) `fig3`：从 Dense 基线的 Q-Former 自注意力取出真实视频的注意力概率（32 个 query × memory bank 加当前帧的 key），存 .npz 再画图。要等 LVU 的 Dense checkpoint |
| 6.2 Figure 5 | `average sliding.pdf`：滑动窗口注意力的平均热图，3 个头，45×45 | ✅ 脚本 / ⏳ 结果 | 同样是 WPS 拼的截图（2025-11-12 创建）。图的上三角有亮点，但代码里的窗口是因果的，上三角应该全是 0，所以这张图不是这份代码画出来的。[repro/analysis/attn_maps.py](repro/analysis/attn_maps.py) `fig5`：用 FA-QFormer 滑动窗口路径的 q、k 重算因果窗口内的 softmax，按层、按头存 .npy 再画图。测试验证了重算结果与 `LocalAttention` 的输出一致。要等 LVU 的 FA-QFormer checkpoint |

## 7. Table 1 其余数据集

| 条目 | 状态 | 交付物 | 说明 |
|---|---|---|---|
| 7.1 LongVideoBench 评测、日志和预测 | ✅ 代码 / ⏳ 结果 | `run_scripts/longvideobench/test.sh`、VQA 选择题评分、`repro/tests/test_mcq_datasets.py` | 用 val 集 1337 道题，协议和 lmms-eval 一致。全部 161.6 GB 已下载并核对，753 个视频已在 gpu-94 上按 1 fps 抽帧。等 MSVD-QA 选出问答 checkpoint 后评测。⚠ 这个数据集只能评测，没有训练集 |
| 7.2 Breakfast | ✅ | 训练脚本 `run_scripts/breakfast/train.sh`；结果在 [docs/accuracy.md](docs/accuracy.md) | FA-QFormer 训满 20 个 epoch，val top-1 **92.11**、top-5 99.15（Breakfast 的 test 就是 val）。MA-LMM（上游）单卡、同样有效 batch 72，val top-1 **91.55**、top-5 99.72（低 0.56，噪声范围内）。Dense 单卡、同样有效 batch 72，val top-1 **92.11**、top-5 99.72（与 FA-QFormer 相同） |
| 7.2 YouCook2 | ⏳ / ⚠ | `lavis/projects/malmm/cap_youcook2.yaml`、`run_scripts/youcook2/` | 有现成代码，但 YouTube 拦了 CloudLab 的下载，视频还没拿到。HF 上有转存：train 有 1115/1182 个，val 有 395/414 个。用转存要 owner 同意，而且数据会不全 |
| 7.2 EPIC-Kitchens-100 | ❌ 建议删除 | — | 原仓库里没有它的代码、数据或结果。需要作者书面确认从 Table 1 删掉 |

## 需要作者或 owner 提供

1. ~~Table 8 的五类视频分类方法，或者书面同意删掉 Table 8。~~ owner 已同意按公开规则重做（[docs/analysis.md](docs/analysis.md)）。
2. Figure 2(a) 用的是哪个数据集和模型；Figure 2(b) 是删掉还是按实测重画。
3. 书面确认从 Table 1 删掉 EPIC-Kitchens-100。
4. Ego4D 许可：填表并完成 HelloSign 签字。HourVideo 的视频要等这一步。
5. 效率一节怎么改写：实测 FA-QFormer 比 Dense 慢，摘要里的 5.7× 和 Table 4 的 7.7× 要删掉或改写。
6. 论文里的命名：FASMM 和代码里的 FA-QFormer 统一用哪个。
