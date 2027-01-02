# 门控统计与注意力图（Table 8、Figure 2(a)、3、5）

论文里这几项只有成品，没有数据和脚本（`DELIVERY.md` 第 6 节）。owner 同意**重做** Table 8：用事先登记、公开的规则给视频分类，再用真实 checkpoint 的门控权重统计。Figure 2(a)、3、5 也用真实运行重画。脚本在 `repro/analysis/`，测试在 `repro/tests/test_analysis.py`。

Table 8、Figure 3、5 已经用 LVU scene 的 checkpoint 跑过（下面「实测（2027-01-02）」）；Figure 2(a) 只画了 FA-QFormer 两条，都是随机水平（见下）。

| 条目 | 脚本 | 输入 | 结果 | 状态 |
|---|---|---|---|---|
| 视频分类 | `classify_videos.py` + `classification_rules.json` | LVU val 视频（带音轨） | `repro/analysis/results/video_categories.csv`、`category_counts.json`、`classification_thresholds.json`、`missing_videos.txt` | ✅ 2027-01-01 在 gpu-67 上跑完（CPU）：1372 个分类，28 个缺视频，规则 v1 未改 |
| Table 8 | `gate_stats.py collect` → `gate_stats.py table` | LVU 上训练好的 FA-QFormer checkpoint + 上面的分类 | `repro/analysis/results/lvu_scene/`：`gates.csv`、`gates_layer_head.npz`、`table8.md`、`table8.tex` | ✅ LVU scene 的 FA-QFormer checkpoint（10 epoch），105 个 val 视频 |
| Figure 3 | `attn_maps.py fig3` | LVU 上训练好的 Dense checkpoint | `repro/analysis/results/lvu_scene/fig3/*.png`（`.npz` 留在 gpu-67） | ✅ LVU scene 的 Dense checkpoint，3 个视频 |
| Figure 5 | `attn_maps.py fig5` | LVU 上训练好的 FA-QFormer checkpoint | `repro/analysis/results/lvu_scene/fig5/*.png`（`.npy` 留在 gpu-67） | ✅ 同 Table 8 的 checkpoint，3 个视频 |
| Figure 2(a) | `fig_duration_accuracy.py` | LongVideoBench 评测的 `*_metrics.json` | `fig2a_duration_accuracy.csv`、`.png` | ⚠️ 画了 FA-QFormer 的零样本和 MSVD-QA checkpoint 两条（`repro/analysis/results/lvb_fig2a/`）；两者都在随机水平，其他方法没有再评 |

## 实测（2027-01-02）

- checkpoint：`runs/lvu_scene_fa_qformer`（FA-QFormer，val 最好的 epoch 6）和 `runs/lvu_scene_dense`（Dense，epoch 9），都是 10 epoch（短于 recipe），结果见 `docs/accuracy.md`「LVU」。
- 在 gpu-67 的 A100（GPU 1，当时空闲、独占）上跑，代码是 main `caa03ab` 加 `4f6403e` 的 `repro/analysis/hooks.py`（`code_version.txt`），命令是 `collect.sh`，日志 `run.log`。
- 修了 `hooks.py` 三处才跑通（`c5de87b`、`f51f2bf`、`4f6403e`）：`setup_logger` 要传目录；要设 `run_cfg.log_dir`；要像 `train.py:103` 那样把 `model.num_frames` 写进数据集配置。第三处不修时 LVU 只读 yaml 里的 10 帧，val top-1 是 81.30，与训练时的 84.35 对不上，这次跑的结果已丢弃（`gpu-67:.../failed/analysis3`）。修后 collect 的 val top-1 **84.35 / top-5 92.75**，与训练日志 epoch 6 完全相同，说明 checkpoint 和设置加载对了。
- **Table 8 结果：三条路径的门控权重几乎相等，且不随视频类型变化。** 每类都是 Global 33.8、Local 33.1、Salient 33.0（%），各类的标准差四舍五入后为 0.0；105 个视频里，任一层、任一头、任一路径的权重在视频之间的标准差最大只有 0.24 个百分点。按层看，Global 从第 1 层的 33.4 升到第 10 层的 34.2，差别也在 1 个点以内；同一层不同头之间最多差约 3 个点（第 3 层）。也就是说，这个 checkpoint 的门控接近均匀（约 1/3），论文 Table 8 里各类视频之间 10–25 个点的差别（例如 Dialog-heavy 的 Salient 45.5 对 Static-scene 的 19.9）这里没有出现。
- 各类视频数（scene 任务的 val 只有 105 个视频，是 1372 个 LVU val 视频的子集）：Action-heavy 17、Dialog-heavy 9、Scene-transition 5、Static-scene 7、Mixed-content 67。
- 局限：只有一个任务（scene）、10 epoch；其他 LVU 任务的 checkpoint 出来后可以再算，看门控是否同样均匀。
- **Figure 2(a)**（`repro/analysis/results/lvb_fig2a/`，在 tommy-dev 上用 `fig_duration_accuracy.py` 读两份 `val_epoch0_metrics.json` 画出）：零样本 20.11 / 25.00 / 19.90 / 24.47，MSVD-QA checkpoint 26.46 / 15.70 / 20.87 / 20.21（15 s / 60 s / 600 s / 3600 s 组，189 / 172 / 412 / 564 题）。总体 22.51 和 20.72，随机猜 21.33，各组的起伏在每组 1 个标准误（约 3–3.5 个点）上下，看不出随时长的趋势。模型不会按选项字母作答，所以 MA-LMM、Dense 没有再花 GPU 评；这张图不能支持论文里「长视频上更好」的说法，建议删去或改成如实的随机水平说明（`docs/paper_revisions.md`「LongVideoBench」）。
- Figure 3、5 用的 3 个视频按类别各取一个（scene val 里按 id 排序的第一个 Action-heavy、Dialog-heavy、Static-scene：`3D2hC2C_Wpw`、`-5twCD8tAMc`、`2sROc10VoBA`，`figure_videos.txt`），只评测 clip 0；这 3 个 clip 模型都分对了（日志里 top-1 100.00，只有 3 个样本）。PNG 在 CloudLab 上用 `--plot-from` 画（gpu-67 的环境没有 matplotlib；CloudLab 上另装了 matplotlib 3.9.2 到 `/data/gaoy31/faq_acc/plotdeps`，torch 用原有的 `faq_repro_test/deps`）。

## 1. 视频分类（预先登记的规则）

规则写在 `repro/analysis/classification_rules.json`（version 1），与脚本在同一个提交里登记。登记时还没有任何 checkpoint 的门控统计，可以用 `git log -- repro/analysis/classification_rules.json` 核对。以后只能升版本号改规则，旧版本的结果要保留。

每个视频测三个量，都用低分辨率、低帧率：

| 量 | 怎么测 |
|---|---|
| motion | 每秒取 2 帧，缩到 128×72 的灰度图，相邻两帧逐像素差的绝对值取平均（灰度范围 0–1）。判为镜头切换的那一对不算 |
| cut_rate | 相邻两帧的 HSV 直方图（H 16 × S 4 × V 4 格，归一化），0.5 × L1 距离大于 0.5 就算一次切换。按视频时长换算成每分钟次数 |
| speech_ratio | 音轨转成 16 kHz 单声道，每 30 ms 一帧，用 webrtcvad（mode 3）判断，取判为语音的帧所占比例。没有音轨时留空，`audio = 0` |

阈值取 LVU val 这批视频的分位数（P75 / P25），由脚本算出后写进 `classification_thresholds.json`，与分类结果一起提交：

| 类别 | 条件 |
|---|---|
| Action-heavy | motion ≥ P75(motion) |
| Scene-transition | cut_rate ≥ P75(cut_rate) |
| Dialog-heavy | speech_ratio ≥ P75(speech_ratio)，分位数只在有音轨的视频里算；没有音轨就不可能是这一类 |
| Static-scene | motion ≤ P25(motion) 且 cut_rate ≤ P25(cut_rate) |
| Mixed-content | 上面的条件一条都不满足，或者满足了不止一条（论文的说法：没有哪一类占主导） |

理由和已知局限见 json 里的 `rationale`。主要有三点：webrtcvad 对音乐也会报语音，所以 Dialog-heavy 实际上是「人声类声音多」；2 fps 会漏掉不到 0.5 s 的镜头；多条条件同时满足时不排先后，一律算 Mixed，不偏向任何一类。

试跑（不是 LVU）：CloudLab 上已下载的 40 个 ActivityNet 视频全部能读，8 个进程 15 s 跑完，40 个都有音轨。`yt2.sh` 的 `bv*[height<=360]` 会选 YouTube 的 360p 音视频合流格式，所以同一队列下载的 LVU 视频应该也有音轨。没有音轨的视频，可以单独下载音频（`yt-dlp -f ba`），用 `--audio-dir` 传给脚本。

在 CloudLab 上运行（LVU 下载完之后）：

```bash
cd /data/gaoy31/faq_analysis/repo && git pull --rebase
export PYTHONPATH=/data/gaoy31/faq_repro_test/deps:/data/gaoy31/faq_analysis/deps PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
python3 repro/analysis/classify_videos.py --videos /data/gaoy31/faq_acc/lvu/videos \
  --ids code/gpu-67/data/lvu/annotation/val.json --out repro/analysis/results --workers 16
# 提交 video_categories.csv、category_counts.json、classification_thresholds.json、missing_videos.txt
```

LVU val 共 1400 个视频（`val.json` 的键，即 7 个子任务 val 的并集）。下载不到的视频列在 `missing_videos.txt` 里，不参与分位数计算。

**实测（2027-01-01）**：实际在 gpu-67 上跑，没有用 CloudLab，因为 LVU 视频已经拷到 gpu-67 的 `/mnt/SSD2_8TB/zechuan/faq_acc/data/lvu/videos`。同一台机器上 GPU 训练在跑，所以用了 `nice -n 19`、`--workers 4`、`OMP_NUM_THREADS=1`。脚本和规则取自 main 0d7ecfe 的拷贝。CPU 依赖装在 `PYTHONPATH` 目录里：av 14.0.1、webrtcvad-wheels 2.0.14、numpy 2.2.6、matplotlib 3.9.2，从 pypi.tuna.tsinghua.edu.cn 镜像下载，没有用任何凭据。那台机器的系统 python 没有 torch，所以 `repro/tests/test_analysis.py` 没在那里跑。

结果：1400 个视频里 1372 个分完类，28 个没有视频文件（全部是 `no file`），0 个读不出来。1372 个都有音轨。类别：Action-heavy 117，Dialog-heavy 116，Scene-transition 134，Static-scene 132，Mixed-content 873。阈值：motion P75 0.0565、P25 0.0304；cut_rate P75 9.59、P25 2.24 次/分钟；speech_ratio P75 0.785。原始数据在 `classification_thresholds.json`。单类样本偏少（每类约 120–130），主要原因是多条条件同时满足时一律算 Mixed。

## 2. Table 8：门控权重

`gate_stats.py collect` 就是 `evaluate.py` 的评测流程，只是在每层 `SparseAttention.gate_mlps[h]` 上挂了 forward hook（`repro/analysis/hooks.py`），不改 `code/`。每个视频的门控权重先在所有 clip、所有帧、32 个 query 上取平均，再在层和头上取平均（每层、每个头的值另存在 `gates_layer_head.npz`）。只统计 query 行，不算排在前面的指令文本 token。消融模型（`pathways` 不全或 `fixed_gates`）会被拒绝。

列的对应关系：`my_nsa.PATHWAYS = ('cmp', 'slc', 'win')` → Global、Salient、Local（`hooks.PATHWAY_NAMES`）。已对照论文第 3.1 节核对：论文写明 Compressed Pathway (Global)、Selected Pathway (Salient)、Sliding Window Pathway (Local)，与 `PATHWAY_NAMES` 一致。`my_nsa.py:51` 原注释 "compressed G, selected L, sliding S" 写错，已改正。

`table` 按类别对每个视频的均值再取平均（表里写 mean ± std 和 n）。平均行和论文一样，是 5 个类别行的平均（论文：31.5 = 25.3、18.7、42.1、38.9、32.5 的平均）。

对照用的论文 Table 8（Global / Local / Salient，%）：Action-heavy 25.3/45.2/29.5，Dialog-heavy 18.7/35.8/45.5，Scene-transition 42.1/28.3/29.6，Static-scene 38.9/41.2/19.9，Mixed-content 32.5/36.8/30.7，平均 31.5/37.5/31.0。

**风险**：论文的规律（对话类偏 Salient、转场类偏 Global 等）不一定能复现。如果复现不出来，就报实测表，论文里解读 Table 8 的那段（第 540 行）要按实测重写，或者删掉。不能为了贴近论文去改分类规则。

## 3. Figure 3 和 Figure 5

- **Figure 3**（Dense 基线）：`DenseAttention` 继承自 `BertSelfAttention`，它的 `dropout` 只作用在注意力概率上，所以在它的输入上挂 hook，取到的就是 softmax 之后的概率。保存 32 个 query 对全部 key（memory bank 加当前帧）的概率，按头取平均，每层都存，帧由 `--frames` 指定（默认第 1、10、50、100 帧）。PNG 画 `--layer` 那一层（默认最后一层）。
- **Figure 5**（FA-QFormer 滑动窗口路径）：用 `LocalAttention` 的输入 q、k 重算 softmax(q kᵀ/√d)，只在因果窗口 0 ≤ i − j ≤ W 内（W = 32）。测试验证了重算的概率乘以 v 等于 `LocalAttention` 的输出。按层、按头保存当前帧 token 对「前 W 个 token 加本帧」的概率，在第 2 帧及以后取平均（第 1 帧前面没有 token）。因果窗口意味着对本帧之后的 token 概率全为 0，论文原图上三角有亮点，与此矛盾（`docs/paper_revisions.md`）。

两个都只评测给定视频的 clip 0，batch size 为 1。

## 4. Figure 2(a)：按时长分组的准确率

LongVideoBench 的选择题评分已经按 `duration_group` 分组（`mcq_video_datasets.py` 里的 `mcq_metrics` 写出 `acc/duration_group/{15,60,600,3600}`），评分器不用改。`fig_duration_accuracy.py` 读每个方法评测输出的 `*_metrics.json`，画准确率随时长分组的折线。四组的时长范围是 8–15 s、15–60 s、3–10 min、15–60 min。

## 5. GPU 上的命令（精度复现那边跑；这里不启动 GPU 任务）

在 gpu-94 上，用和 `repro/accuracy/train.sh` 相同的环境。`RUN` 是 LVU 训练的输出目录。训练时的 `--options` 从 `$RUN/command.txt` 原样取出，后面追加的选项会覆盖前面的同名选项。

```bash
S=/mnt/HDD3_2TB/zechuan/faq_acc; REPO=<本仓库在 gpu-94 上的副本，提交不早于加入 repro/analysis 的那个>   # $S/repo 是 be9fb32 的副本，没有这些脚本
export PYTHONNOUSERSITE=1 TORCH_HOME=$S/weights/torch HF_HOME=$S/weights/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<空闲卡>
opts() { set -f; OPTS=($(sed -n 's/.* --options //p' $1/command.txt)); set +f; }   # 训练时的 --options
ckpt() { find $1 -name checkpoint_best.pth | head -1; }   # LAVIS: $RUN/<数据集>/<模型>/train/<配置>/

# Table 8：FA-QFormer 的 LVU checkpoint（例如 RUN=$S/runs/lvu_genre_fa_qformer）
RUN=<FA-QFormer LVU 运行目录>; opts $RUN; G=$S/analysis/gates_$(basename $RUN)
$S/env/py310/bin/python -m torch.distributed.run --nproc_per_node=1 --master_port=34691 \
  $REPO/repro/analysis/gate_stats.py collect --out $G --cfg-path lavis/projects/malmm/cls_lvu.yaml --options "${OPTS[@]}" \
  model.load_finetuned True model.finetuned $(ckpt $RUN) run.evaluate True run.valid_splits "['val']" run.output_dir $G
$S/env/py310/bin/python $REPO/repro/analysis/gate_stats.py table --gates $G/gates.csv \
  --categories $REPO/repro/analysis/results/video_categories.csv --out $G
# 核对：$G 下 LAVIS 打出的 val 指标应等于该运行的最好 val 指标，否则 checkpoint 没加载对

# Figure 5：同一个 FA-QFormer checkpoint；Figure 3：Dense 的 LVU checkpoint（RUN=<Dense LVU 运行目录>）
V=<3 个 LVU val 视频 id，逗号分隔，从 video_categories.csv 里挑，例如 Action、Dialog、Static 各一个>
$S/env/py310/bin/python -m torch.distributed.run --nproc_per_node=1 --master_port=34692 \
  $REPO/repro/analysis/attn_maps.py fig5 --out $S/analysis/fig5 --videos $V --cfg-path lavis/projects/malmm/cls_lvu.yaml \
  --options "${OPTS[@]}" model.load_finetuned True model.finetuned $(ckpt $RUN) run.evaluate True \
  run.valid_splits "['val']" run.batch_size_eval 1 run.output_dir $S/analysis/fig5 --no-png
#   fig3：把 fig5 换成 fig3、RUN 换成 Dense 的运行目录（它的 command.txt 里是 qformer_attn_type dense）、--out 换成 .../fig3
#   PNG：GPU 环境没有 matplotlib，把 $S/analysis/fig5、fig3 拷到 CloudLab 后运行
#   python3 repro/analysis/attn_maps.py fig5 --out <拷过来的目录> --plot-from（fig3 同理）

# Figure 2(a)：LongVideoBench 评测（run_scripts/longvideobench/test.sh）跑完之后，每个方法一个 metrics 文件
# （在 CloudLab 上运行，需要 matplotlib；metrics 文件很小，拷过去即可）
python3 repro/analysis/fig_duration_accuracy.py --out <输出目录> \
  FA-QFormer=<.../result/val_epochbest_metrics.json> Dense=<...> MA-LMM=<...>
```

GPU 环境（`$S/env/py310`，`PYTHONNOUSERSITE=1`）没有 matplotlib：`gate_stats.py` 不需要它；`attn_maps.py` 加 `--no-png` 只存数组，PNG 在 CPU 上用 `--plot-from` 画。`classify_videos.py` 只在 CPU 上跑，额外依赖见 `repro/requirements-cpu-test.txt` 末尾。

## 6. 测试

```bash
python3 repro/tests/test_analysis.py -v   # CPU，约 3 s
```

测试内容：用 PyAV 合成的视频（静止、平移、每秒切换一次、带静音音轨）验证三个特征；用构造的特征表验证分类规则；在随机初始化的小模型上，把门控 MLP 固定成 (0.2, 0.3, 0.5)，验证它落在 Global、Salient、Local 三列；验证重算的滑动窗口概率与 `LocalAttention` 的输出一致，并且是因果的；Figure 3 和 Figure 5 的 dry-run；读取 metrics 文件。`gate_stats.py collect --dry-run`、`attn_maps.py fig3|fig5 --dry-run` 也可以单独运行。
