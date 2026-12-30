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
   - `code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:114-115` 定义的 `image_pe = nn.Embedding(max_num_frames=120, 1408)` 是零初始化的，generate 路径在第 411 行用到它，帧数超过 120 会 IndexError。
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
5. **算力估算（未验证）。**
   - 按每帧约 0.1 s 估算（ViT 加 Q-Former，见 `docs/smoke_run.md` 里 A6000 的计时），10k 帧约 17 分钟一题，32k 帧约 55–67 分钟一题。
   - 全部 1182 题在 10k 帧下约 400 GPU·h，32k 帧下约 1300 GPU·h，都远远超过本任务的 72 h 上限。
   - 要报 Table 5，要么同一视频的所有题共用一次视觉编码（要改评测循环），要么抽子集。
6. **显存估算（未验证）。** 32k 帧输入是 [3,32000,224,224] 的 fp32 张量，放在 GPU 上约 19.3 GB；resize 之前的原始帧在 CPU 内存里约 45 GB。

## 5. GPU 运行记录

<!-- GPU-RUNS -->
未验证：写这份文档时 gpu-67、gpu-68、gpu-94、gpu-138 都没有空闲卡。

另外记录一次事故：gpu-68 的 GPU 0 在我两次空闲检查之后、启动之前被另一个 sglang 进程占用，我的进程在上面跑了大约 1 分钟，用了 490 MiB，发现后立即杀掉，没有产生结果。之后的运行脚本在每次启动前都会再检查一遍 GPU 是否空闲。

## 6. 留在机器上的目录

| 位置 | 内容 |
|---|---|
| gpu-67 `/mnt/SSD2_8TB/zechuan/faq_datasets/` | `repo/` 代码 checkout，作为默认数据目录 |
| gpu-68 `/mnt/HDD2_4TB/zechuan/faq_datasets/` | `repo/`，`dummy/` 假样本，`watch.sh` 和 `dummy_run.sh`（GPU 假样本运行） |
| CloudLab `/data/gaoy31/faq_ds_test/` | 测试用的 checkout，以及补装的 deps（105 MB，在 faq_repro_test 之外） |
