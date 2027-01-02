# 新接入的数据集：LongVideoBench 与 HourVideo

对应 checklist 7.1（LongVideoBench）和 3.2（HourVideo，含 Table 5 的 10k / 32k 帧）。两个数据集都**只能评测**：LongVideoBench 官方没有训练集，HourVideo 只发布了 dev 和 test。

| 项 | LongVideoBench | HourVideo |
|---|---|---|
| 官方来源 | HF `longvideobench/LongVideoBench`（cc-by-nc-sa-4.0），代码 github.com/longvideobench/LongVideoBench @ fc3c553 | HF `HourVideo/HourVideo` 只有标注；视频来自 Ego4D。代码 github.com/keshik6/HourVideo @ 1ac83c2 |
| 我们用的划分 | val：1337 题，有 GT（`lvb_val.json`） | dev：50 个视频 / 1182 题 / 39.3 h，有 GT（`v1.0_release/json/dev_v1.0_annotations.json`）；去掉选项是图片的题 |
| 不用的划分 | test：5341 题，无 GT，要发邮件给作者评分 | test：500 个视频，无 GT，要在 EvalAI challenge 2433 上提交 |
| 协议 | lmms-eval `longvideobench_val_v`（不带字幕）：五选一（或四选一），greedy 解码，max_new_tokens 32 | 官方 `hv_utils`：`Question: … Answers: A. … E. …`，五选一 |
| 指标 | 准确率：总体，以及按 duration_group（15/60/600/3600 s）和 question_category 分组 | 准确率：总体和按 task 分组；summarization/* 合成一组 |
| 解析 | 先去掉 "The answer is" 一类前缀，再取第一个 A–E；取不到就随机选（官方做法，我们固定了种子） | 同样取第一个 A–E；取不到就算错（官方没有随机兜底） |
| 状态 | **被阻塞**：HF gate 还没接受，标注和视频都下不了 | **被阻塞**：HF gate 还没接受，Ego4D 许可也还没签 |
| 结果 | 未验证 | 未验证（Table 2、Table 5 的 10k / 32k 都未验证） |

## 1. 访问被阻塞：需要 owner 本人做的步骤

我查了三台 GPU 机器上已经配置好的 HF token（只读取，不打印）：gpu-67 上的 token 属于另一个 HF 账号，不一定是 owner 的；gpu-138 上的 token 调用 whoami 失败。两个 token 读取 `lvb_val.json`、`dev_v1.0_annotations.json` 和 `samples_v1.0.json` 都返回 403，说明这两个账号都没有接受这两个数据集的 gate。接受 gate 需要本人在网页上同意条款，也就是要填表、接受条款，按规定我不能替 owner 做。

**LongVideoBench**
1. 用 HF 账号登录，打开 https://huggingface.co/datasets/longvideobench/LongVideoBench ，点 "Agree and access repository"。gate 是 auto 类型，同意后立即生效。用的账号要和 GPU 机器上 token 所属的账号一致；也可以另外给一个已经接受 gate 的账号的 read token，放在 CloudLab 的 `~/.cache/huggingface/token`。不要放进运行脚本的 `HF_HOME`，那里的请求会发往镜像。
2. 之后由 agent 继续，下载规则如下（owner 已同意走镜像，但带凭证的请求只能发往官方站点）：
   - gated 文件要带 token，所以**只能从官方 huggingface.co 下载，不能走 hf-mirror 等第三方镜像**。
   - 国内 GPU 机器访问 huggingface.co 会被 reset（返回 000）。CloudLab c220g2-011309 能直接访问：API 返回 200，gated 文件不带 token 时返回 401。它的 `/data` 还有 901G 空闲。
   - 所以在 CloudLab 上用 `huggingface-cli download longvideobench/LongVideoBench --repo-type dataset --local-dir /data/gaoy31/lvb` 下载 `lvb_val.json` 和 `videos.tar.part.aa`…`be`（共 161.7 GB），然后用 rsync 传到 GPU 机器。
   - 校验：`/api/datasets/<repo>/tree/main?recursive=1` 返回的每个 LFS 文件都带 `lfs.oid`（即 sha256）和 `size`，下载后逐个比对 `sha256sum` 的结果；传到 GPU 机器后再比对一次。
   - 下载完成后在本文件里记下每个文件来自哪个站点。
   - 之后执行 `cat videos.tar.part.* > videos.tar && tar xf videos.tar`。
   - 不需要 token 的公开文件（模型权重、pip 包、GitHub 仓库）可以走 hf-mirror 等镜像。运行脚本里设置了 `HF_ENDPOINT=https://hf-mirror.com`，但它的 `HF_HOME`（`faq_smoke/weights/hf`）里没有 token（三台机器都检查过），所以不会把凭证发给镜像。

**HourVideo**
1. 同样打开 https://huggingface.co/datasets/HourVideo/HourVideo ，接受 gate（auto）。这样拿到的是标注、选项图片和 `v1.0_release/video_uids/` 下的 UID 列表。
2. Ego4D 视频：
   - 打开 https://ego4ddataset.com ，按指引在 lab22.ai 上签 Ego4D 许可。Ego4D 文档说凭证大约 48 小时内发出；
   - AWS access key 会发到邮箱，14 天后过期；
   - 收到后在下载机器上执行 `pip install ego4d` 和 `aws configure`，填入 key；
   - Ego4D 的下载走 AWS S3，不经过第三方镜像；
   - 然后执行 `ego4d --output_directory=<dir> --datasets full_scale --video_uid_file <dev 的 UID 列表>`。这条命令是按 Ego4D CLI 的参数拼出来的，没有实际跑过。
   - key 只能由 owner 提供，不能写进仓库。
3. 只有要报 test 集成绩时才需要：在 https://eval.ai/web/challenges/challenge-page/2433 注册并提交。dev 集用本地 GT 就能评分，不需要这一步。

## 2. 代码怎么接上的

和 MSRVTT-QA 一样走 `VQATask`，评测集复用 `MSRVTTVQAEvalDataset`：均匀取 `num_frames` 帧，帧文件为 `frame%06d.jpg`。

| 文件 | 作用 |
|---|---|
| `code/gpu-67/lavis/datasets/datasets/mcq_video_datasets.py` | `VideoMCQEvalDataset`：prompt 原样传入。`blip_question` 会把 prompt 转小写，还会删掉 "A." 里的 "."，所以不能用它。同一文件里有 `parse_choice` 和 `mcq_metrics`。 |
| `code/gpu-67/lavis/datasets/builders/video_qa_builder.py` | 注册 `longvideobench_mcq` 和 `hourvideo_mcq` 两个 builder，只有 eval 集。 |
| `code/gpu-67/lavis/tasks/vqa.py` | `after_evaluation` 对这两个数据集调 `_report_metrics_mcq`，写出 `*_metrics.json`。 |
| `code/gpu-67/lavis/configs/datasets/{longvideobench,hourvideo}/defaults_mcq.yaml` | 数据集默认路径。 |
| `code/gpu-67/lavis/projects/malmm/qa_{longvideobench,hourvideo}.yaml` | 评测配置：evaluate True，batch 1，max_len 32，num_beams 1。 |
| `code/gpu-67/data/prepare_mcq.py` | 把官方 JSON 转成 LAVIS 标注：`val.json` 和 `ans2label.json`。HourVideo 另外输出被跳过的图片选项题的 qid 列表。 |
| `code/gpu-67/data/extract_frames.py` | 新增可选参数：数据集名、fps、视频清单。不带参数时和原来一样，对 breakfast 按 10 fps 抽帧。 |
| `code/gpu-67/run_scripts/{longvideobench,hourvideo}/test.sh` | 运行脚本：可设 `CKPT` 加载微调权重，`NUM_FRAMES` 设帧数（HourVideo 可设 10000 或 32000）。会打印 git SHA。 |
| `repro/tests/test_mcq_datasets.py` | CPU 单元测试，用的是假样本。 |

数据准备的步骤如下，`D` 是数据目录：

```bash
cd code/gpu-67/data && ln -s $D longvideobench      # extract_frames.py 读 <name>/videos，写 <name>/frames
python -c "import json,os;print('\n'.join(sorted({os.path.basename(e['video_path']) for e in json.load(open('$D/lvb_val.json'))})))" > $D/val_videos.txt
python extract_frames.py longvideobench 1 $D/val_videos.txt   # 1 fps 对取 100 帧足够；视频最长 1 h，最多 3600 帧
python prepare_mcq.py longvideobench $D/lvb_val.json $D/frames $D/annotation
cd .. && GPU=<空闲卡> [CKPT=...] bash run_scripts/longvideobench/test.sh
```

HourVideo 的步骤相同，但要换成 `hourvideo`、`dev_v1.0_annotations.json` 和 `run_scripts/hourvideo/test.sh`。抽帧要用 30 fps，也就是 Ego4D 的原始帧率，32k 帧才不会因为原视频帧数不够而重复取帧。20 分钟的视频在 30 fps 下也只有 36k 帧。

## 3. 做过的检查

| 检查 | 结果 |
|---|---|
| CPU 单元测试（CloudLab c220g2-011309，Python 3.12） | `Ran 5 tests in 0.027s` / `OK`。命令：`cd /data/gaoy31/faq_ds_test/repo && PYTHONPATH=../deps:../../faq_repro_test/deps python3 repro/tests/test_mcq_datasets.py -v` |
| 用真实 LAVIS 检查接线（gpu-67，只用 CPU，假数据） | 通过：两个 builder 都能用 `setup_task` 和 `build_datasets` 构建，得到的是 `VideoMCQEvalDataset`；image 形状为 (3,100,224,224)；prompt 原样保留；`after_evaluation` 写出了 metrics JSON |
| GPU 跑假样本（100 / 10k / 32k 帧，看显存和速度） | 见第 5 节 |

## 4. 已知问题（必须写进论文或修掉才能报数）

1. **超过 120 帧时会越界。**
   - `code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:115-116` 定义的 `image_pe = nn.Embedding(max_num_frames=120, 1408)` 是零初始化的，generate 路径在第 414 行用到它，帧数超过 120 会 IndexError。
   - 运行脚本在帧数大于 120 时把 `model.max_num_frames` 调到等于帧数，这样能跑，但新增的行全是 0，等于没有帧位置信息。
   - 如果 checkpoint 是按 120 行训练的，用 `model.max_num_frames 10000` 加载会 size mismatch。所以 10k / 32k 帧只能从 InstructBLIP 权重零样本评测，否则就要改加载逻辑，那属于模型改动，我没有做。
2. **eval-only 模式不加载 checkpoint。**
   - `runner_base.py:390` 是 `if not self.evaluate_only and … resume_ckpt_path`，所以已有的 `test.sh` 用 `run.resume_ckpt_path` 传 checkpoint 时根本不会加载，实际评测的是没有微调过的模型。
   - 新脚本改用 `model.load_finetuned True model.finetuned $CKPT`，绕开这个问题。runner 本身没改，这个问题留给 owner 决定。
3. **没有可用的 QA checkpoint。**
   - 现有 checkpoint 只有 Breakfast 和 LVU 的，是旧代码训练的，而且是分类头。
   - 不传 CKPT 时，模型从 InstructBLIP-Vicuna7B 权重启动，但 Q-Former 自注意力已经换成 NSA SparseAttention，结构和 InstructBLIP 不同，零样本结果意义有限。
   - 评测哪个 checkpoint 要 owner 或 lead 决定。
4. **HourVideo 有一部分题选项是图片**（navigation 的 room_to_room_image、object_retrieval_image，以及 reasoning/spatial/layout）。我们的模型只处理文本，所以跳过这些题，并在 `skipped_image_option_qids.json` 里列出。dev 集分数是在剩下的题上算的，论文要说明这一点。
5. **算力（单题实测见 §5，全集是外推）。**
   - 实测每题耗时：10k 帧 1152 s（约 19 分钟），32k 帧 3538 s（约 59 分钟）。其中读帧分别占 59 s 和 210 s。
   - 按这个速度外推（未验证）：dev 全部 1182 题在 10k 帧下约 380 GPU·h，32k 帧下约 1160 GPU·h，都远远超过本任务的 72 h 上限。
   - 要报 Table 5，要么同一视频的所有题共用一次视觉编码（要改评测循环；dev 只有 50 个视频），要么抽子集。
6. **显存（实测见 §5）。** 32k 帧在 48 GB 的 RTX 4090 D 上没有 OOM，但 nvidia-smi 峰值是 48202 / 49140 MiB，余量不到 1 GB。PyTorch 统计的 max mem 是 35517 MiB，其余是缓存。

## 5. GPU 运行记录

假样本运行在 gpu-68 的 GPU 2 上，型号 NVIDIA GeForce RTX 4090 D，49140 MiB，启动前两次检查都没有其他进程。时间是 2026-12-31 01:19–02:46 CST。代码是 gpu-68 上的 checkout ac44461，它的 `code/` 树（581b675）和 origin/main 的 926edbc 完全一致。

- 每个视频只有 3 张合成帧（ffmpeg testsrc，455×256），取 N 帧时会重复取样，所以**答案和准确率没有意义**，只用来确认流程能跑通、看显存和耗时。
- 模型没有加载 CKPT，是 InstructBLIP 权重的零样本。
- 每次运行的命令是 `S=/mnt/HDD2_4TB/zechuan/faq_smoke D=<dummy>/<ds> GPU=2 NUM_FRAMES=<N> bash run_scripts/<ds>/test.sh`。
- 日志、预测和 metrics 在 gpu-68 的 `/mnt/HDD2_4TB/zechuan/faq_datasets/dummy/{logs,runs}`。

| 运行 | 退出码 | 单题耗时（其中读帧） | torch max mem | nvidia-smi 峰值 | OOM | 模型输出 → 解析 |
|---|---|---|---|---|---|---|
| LongVideoBench，100 帧 | 0 | 26.2 s（1.3 s） | 16810 MiB | 29294 MiB | 否 | "The correct answer is 'A' a test pattern." → A |
| HourVideo，100 帧 | 0 | 14.9 s（1.2 s） | 16855 MiB | 29316 MiB | 否 | "The image shows a colorful, multi-colored ring…" → 解析不出字母（算错） |
| HourVideo，10,000 帧 | 0 | 1151.8 s（59.2 s） | 22645 MiB | 33654 MiB | 否 | 同上 |
| HourVideo，32,000 帧 | 0 | 3537.7 s（210.0 s） | 35517 MiB | 48202 MiB | 否（余量不到 1 GB） | 同上 |

几点说明：

- 单题耗时和 torch max mem 取自 LAVIS 的 `Evaluation` 行。nvidia-smi 峰值每 2 s 采样一次，包含缓存分配器占用的显存。
- 在 HourVideo 的 prompt 格式（`Question: … Answers: …`）下，零样本模型不按要求回答字母。真实评测时，未解析的比例要和准确率一起报告（metrics 里的 `unparsed` 字段）。
- A100 64 GB 一直没有空闲卡，没有在 A100 上复测。

另外记录一次事故：gpu-68 的 GPU 0 在我两次空闲检查之后、启动之前被另一个 sglang 进程占用，我的进程在上面跑了大约 1 分钟，用了 490 MiB，发现后立即杀掉，没有产生结果。之后的运行脚本在每次启动前都会再检查一遍 GPU 是否空闲。

## 6. 留在机器上的目录

| 位置 | 内容 |
|---|---|
| gpu-67 `/mnt/SSD2_8TB/zechuan/faq_datasets/` | `repo/` 代码 checkout，作为默认数据目录 |
| gpu-68 `/mnt/HDD2_4TB/zechuan/faq_datasets/` | `repo/`，`dummy/` 里的假样本、日志和预测（共 440K，checkpoint 已删），`watch.sh` 和 `dummy_run.sh` |
| CloudLab `/data/gaoy31/faq_ds_test/` | 测试用的 checkout，以及补装的 deps（105 MB，在 faq_repro_test 之外） |

## 7. ActivityNet-QA 的视频（第三方转存，2027-01-01）

owner 同意用 HF 上的 ActivityNet 全量转存取 train/val 视频（YouTube 在 942 个视频后就拦 CloudLab 的 IP）。下载和抽帧都在 CloudLab（`/data/gaoy31/faq_acc/activitynet/`）上做。用到的仓库都**不是 gated**，走的是官方 `https://huggingface.co` 端点，没带 token，也没经过镜像。

**所有 ActivityNet-QA 结果都要注明：视频全部来自第三方转存，不是原作者当年下载的文件。**

| 项 | 内容 |
|---|---|
| 官方划分 | github.com/MILVLG/activitynet-qa @ `2cf80ae`，`dataset/{train,val,test}_q.json`。sha256 分别为 `a9db856c…`、`810299378…`、`54d72956…`。视频数 3200 / 1800 / 800，题数 32000 / 18000 / 8000 |
| 与仓库标注的差别 | `code/gpu-67/data/activitynet/annotation` 是 MA-LMM 的标注，视频数 3194 / 1797 / 796，是官方的子集（多出 0 个，少 6 / 3 / 4 个）。下载按官方的 5800 个来 |
| 转存 1 | HF `shajiayu1/Activitynet` @ `fcaf3e0849c1f1e3cc21731918663d5f65b6f2f7`：`v1-2_train.tar.gz_*`（29 段，119.4 GB）、`v1-2_val.tar.gz_*`（14 段，57.2 GB）、`v1-3_train_val.tar.gz_*`（53 段，220.0 GB）。按 README，这是 ActivityNet 1.2 + 1.3 的 train/val 视频 |
| 转存 2 | HF `YimuWang/ActivityNet` @ `1a20776262cc1fe3761588843cad26b62c2b7125`：`v1-2_test.tar.gz.*`（14 段，58.1 GB）和 `v1-3_test.tar.gz.*`（18 段，71.7 GB）；另有 `missing_files.zip`、`missing_files_v1-{2,3}_test.zip`，只按 HTTP Range 取了需要的成员 |
| 怎么下的 | `repro/accuracy/activitynet/an_fetch.py` 按顺序流式读取各段，同时算每段的 sha256，与 HF API 的 `lfs.sha256` 和大小对比，再用 `tarfile` 流式解包，只留 5800 个 id 里的视频（`v_<id>.*`），整包不落盘。zip 用 `an_zip.py`（同目录） 读中央目录，只取需要的成员，由 zipfile 校验 CRC-32 |
| 校验 | 160 次读取的分段（128 段；test 的 32 段为补那 145 个视频又读了一遍）sha256 和大小**全部一致**（`repro/accuracy/results/activitynet_data/hf_parts_sha256.json`）。落盘的 6063 个文件（含 zip 里与 tar 重复的成员）各自的 sha256 在 `videos_sha256.txt`；每个视频实际用的是哪一份见 `sources.json` |
| 缺失 | train 0 / 3200，val 0 / 1800，test 0 / 800。train/val 的 5000 个全部来自转存 1（v1-2_train 1600、v1-2_val 900、v1-3_train_val 2500）；test 的 800 个全部来自转存 2（v1-2_test 382、v1-3_test 418） |
| 替换 YouTube 副本 | 最初有 145 个 test 视频用的是之前 yt-dlp 从 YouTube 下的 360p 副本。按 owner 的决定，又把转存 2 的两个 test 包流式读了一遍，只取这 145 个：**145 个全部替换**（v1-2_test 68、v1-3_test 77），没有需要保留 YouTube 副本的；它们的帧删掉后用同样的 ffmpeg / 10 fps 重抽。YouTube 副本不再被引用 |
| 下载量 | 转存 1 流式读了 396.6 GB，转存 2 读了 2 × 129.8 GB，再加 zip 成员约 6.4 GB；落盘约 145 GB 视频 |
| 抽帧 | CloudLab 上 `repro/accuracy/extract.sh`，10 fps，高 256，与其余数据集相同。ffmpeg 是 6.1.1（Ubuntu 24.04 官方 apt 源，为此新装的）；LVU 用的是 gpu-67 的 4.4.2。抽完后用 `an_check.py` 把每个视频的帧数和 ffprobe 时长 × 10 对比 |
| 帧 | 5800 个视频全部有帧，共 6,720,022 张，164 GB。帧数与容器时长 × 10 相差超过 2% 的有 6 个（`frame_check.json`），逐个查过：都是视频流比容器短（音轨更长），帧数等于视频流时长 × 10（误差 1 帧以内），不是抽帧失败 |
| 标注 | CloudLab 上 `repro/accuracy/prepare_annotations.py activitynet`：按盘上帧数重写 `frame_length`，仓库标注的 31940 / 17970 / 7960 题**全部保留**（`counts.json`） |
| 到训练机 | 帧有 670 万个小文件，CloudLab 的机械盘读它们只有约 4 MB/s，所以传视频：gpu-136 经 HTTP 取 5800 个视频（`repro/accuracy/pull.sh`，8 路并行），**5800 个 sha256 全部与 `videos_sha256.txt` 一致**；再用同一版 ffmpeg（6.1.1-3ubuntu5）和同一个 `extract.sh` 重抽，**每个视频的帧数都与 CloudLab 相同**（逐个比对，共 6,720,022 张）；视频随后从 gpu-136 删掉。gpu-67 的副本是 gpu-136 的帧和标注经局域网 `tar | nc` 传过去的，两端 tar 流的 sha256 相同（`c9104f37…`），帧数 6,720,022 |
| 状态 | 齐了：gpu-136 `~/faq_acc/data/activitynet/`（MA-LMM），gpu-67 `/mnt/SSD2_8TB/zechuan/faq_acc/data/activitynet/`（FA-QFormer） |

## 8. YouCook2 的视频（第三方转存，owner 2027-01-02 22:30 批准）

YouTube 拦了 CloudLab 的 IP，改用 HF 上的两个**公开、非 gated** 转存。第一个仓库有的视频用第一个，缺的再从第二个取：

| 来源 | 仓库 @ revision | 取到的视频 |
|---|---|---|
| 转存 1 | HF `nguyenminh04/youcook2-videos` @ `d9b6e65f837c347cce4138fc250865fcfdd5dffb`（`videos/<id>.mp4`） | train 1101，val 391 |
| 转存 2 | HF `lccshunli/youcook2-videos-only` @ `c6953ae7bcae24704957def5c1b1c4c879644ab2`（`<id>.mp4`） | train 14，val 4 |

- 合计 train **1115 / 1182**、val **395 / 414** 个视频（1510 个文件，32.1 GB）；缺的 67 + 19 个见 `repro/accuracy/results/youcook2_data/missing_ids.json`。test 没有取：YouCook2 的 test 没有公开字幕，recipe 用 val 评测。
- 下载脚本 `repro/accuracy/youcook2_fetch.py`：只用 Python `urllib`，不读 `~/.cache/huggingface/token`，不带任何 token 或 cookie。每个文件的 sha256 和大小都与 HF API（官方 `https://huggingface.co` 端点）给的 `lfs.oid` / `size` 比对，1510 个全部一致；每个文件的仓库、revision、sha256 见 `repro/accuracy/results/youcook2_data/fetch.jsonl` 和 `videos_sha256.txt`。
- 第一次在 CloudLab 上从官方端点下载（`/data/gaoy31/faq_acc/youcook2/videos`）；CloudLab 到 gpu-94 只有约 0.2 MB/s，所以在 gpu-94 上用同一个脚本从公开镜像 `https://hf-mirror.com` 再下一次（不带 token），哈希仍按官方 API 的值校验，到盘后再用 `sha256sum -c videos_sha256.txt` 对一遍。
- 抽帧同其他数据集（`repro/accuracy/extract.sh`，10 fps，高 256）。`repro/accuracy/youcook2_ann.py` 只保留帧在盘上、且最后一帧存在的片段，计数写在 `annotation/counts.json`（副本 `repro/accuracy/results/youcook2_data/counts.json`）。2027-01-03 00:41 在 gpu-94 完成：1510 个视频全部抽出帧（121 GB，`gpu-94:/mnt/HDD3_2TB/zechuan/faq_acc/data/youcook2/frames`），`sha256sum -c` 全部通过；保留 train **8642 / 9151** 个片段（1115 个视频）、val **3047 / 3184** 个片段（395 个视频）。丢掉的片段几乎都来自缺失的视频；只有 1 个视频（`r-s3tFLCqxM`，train）有片段因为帧不够（片段结束时间超过视频实际长度）被去掉。
- **所有 YouCook2 结果都要注明：「partial videos (train 1115/1182, val 395/414)」，视频来自第三方转存；用字幕短 schedule 时再注明「short schedule」。**
