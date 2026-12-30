# GPU 冒烟训练（2026-12-30）

**这不是论文复现。** 只在 Breakfast 的一个小子集上训练了 1 个 epoch（320 步），学习率还在 warmup 阶段。下面的数字只说明修复后的代码能在 GPU 上完整跑通，以及大致的显存和速度。论文 Table 2–8 仍为 `未验证`。

## 结论

| 项目 | 结果 |
|---|---|
| 端到端 | 能跑通：建模型、训练 320 步、val 评测、保存 checkpoint、加载 checkpoint 做 test 评测，进程正常退出 |
| 机器 | gpu-67（`7T83-8xA100-67`），1 张 NVIDIA A100-SXM-64GB（GPU 1），驱动 580.178.04 |
| 代码 | `d54acf96bf1bed1f2eef27df7d6cb6aeda88bbf1` |
| 峰值显存 | 21580 MiB（`torch.cuda.max_memory_allocated`，第 20 步后不再增长） |
| 速度 | 15.69 s/步（`Total time: 1:23:41 (15.6928 s / it)`），每步 1 个视频、100 帧，约 6.4 帧/s |
| loss | 第 0 步 0.8639，第 310 步 1.2588，320 步平均 1.1538；每步只有 1 个样本，波动很大（0.16–5.16），看不出趋势 |
| 评测 | val 和 test 都是同一组 20 个视频，top1 70.00、top5 100.00。样本太少，不能当作精度 |
| 总耗时 | 1:32:16（含两次评测，每次约 4 分钟，12.7 s/视频） |

逐步的 loss 和日志摘录见 `repro/smoke/smoke_gpu67.log`。日志里还有一条 “Flash Attention未安装，将使用标准注意力机制”：LLM 用的是标准注意力（`modeling_llama.py` 本来就禁用了 Flash Attention）。

### Triton kernel 是否被调用

上面这次训练的选块注意力全部走 PyTorch 实现：在 `d54acf9` 的代码里，训练中总有 gates，带 memory bank 的调用有 query offset，kernel 都不支持。

现在 kernel 支持这些情况（`docs/fixes.md`“什么时候用 Triton”）。在 gpu-138 的 1 张 RTX A6000（GPU 2）上，用与 `smoke.sh` 相同的参数，在 `train.py` 前面加上 `repro/smoke/profile_step.py`，各跑了 6 步（不是完整训练）。`use_triton_kernel True` 时每步调用 kernel 1200 次（100 帧 × 12 层），其中 1188 次有 query offset，1200 次都带 gates 和 key mask。每帧 44 个 token（32 个查询加 12 个文本 token），memory bank 满了以后 key 长 924。原始输出见 `repro/smoke/profile_gpu138.txt`。

**编译后的对照**：`TritonKernelTests` 在 A6000 上 5 项全部通过（`Ran 5 tests in 8.368s`，`OK`；triton 3.1.0，torch 2.5.1+cu124）。各种情况的相对误差在 1.7e-4 到 1.1e-2 之间，最大的是只有 1 个查询的情况，原因是 fp16 舍入（同一组测试用 fp32 的 kernel 在 CPU 上运行，误差不超过 1.1e-5，见 `docs/fixes.md`）。gpu-67 的 A100 和 gpu-68 的 RTX 4090 D 上也编译运行过同一组测试，误差与 A6000 上同一数量级，最大也是这个 1.1e-2。当时的容差是 5e-3，所以这一项判为失败，其余全部通过。

**选块路径的基准**（`repro/triton_benchmark.py 44 0`）：输入取自上面的配置，batch 1，前向和反向都在 fp16 autocast 下运行。时间是 20 次的中位数，显存是这条路径运行时的峰值增量：

| memory bank 中的帧数 | q × k | PyTorch：前向 / 前向+反向（ms） | Triton：前向 / 前向+反向（ms） | 峰值显存 PyTorch / Triton（MiB） |
|---|---|---|---|---|
| 0 | 44 × 44 | 0.532 / 1.051 | 0.364 / 0.832 | 0.5 / 0.7 |
| 4 | 44 × 220 | 0.534 / 1.079 | 0.365 / 0.936 | 2.7 / 1.9 |
| 20 | 44 × 924 | 0.539 / 1.115 | 0.375 / 0.831 | 11.7 / 7.1 |

两条路径的输出以及 q、k、v、gates 的梯度，相对误差都不超过 7.3e-4。每帧最后 10 个 token 是 padding 时（`44 10`），显存相同，时间相差不超过 0.13 ms。

**一步训练的分解**（第 2–5 步的中位数）：

| 部分 | Triton 开 | Triton 关 |
|---|---|---|
| 前向（s） | 12.544 | 12.820 |
| 　ViT（100 帧） | 1.867 | 1.919 |
| 　Q-Former（100 帧） | 9.506 | 9.816 |
| 　　其中 SparseAttention（1200 次） | 7.907 | 8.220 |
| 　LLM | 0.035 | 0.036 |
| 反向（s） | 0.218 | 0.222 |
| 　LLM | 0.047 | 0.048 |
| 　Q-Former 及其余部分 | 0.170 | 0.174 |
| 　　其中 SparseAttention | 0.099 | 0.102 |
| 峰值显存（GiB）：ViT / Q-Former / LLM 前向，反向 | 18.40 / 19.37 / 18.58，18.53 | 18.46 / 19.49 / 18.64，18.58 |

- 只有最后一帧的 Q-Former 输出交给 LLM，memory bank 又是 detach 的，所以反向只经过最后一帧，一共只要 0.2 s。
- 一步的时间主要花在 Q-Former 逐帧的前向上，其中八成多在 SparseAttention：平均每次 6.6 ms，而选块路径只占约 0.4 ms（见上面的基准），其余时间花在 SparseAttention 的其他部分。
- 打开 Triton 后，每步前向少用 0.28 s（约 2%），峰值显存少 0.1 GiB。
- 计时前后都调用了 `torch.cuda.synchronize`，每次调用 SparseAttention 也是这样。所以这些时间比不计时的时候长，也不能和上面 A100 上的 15.69 s/步直接比较：机器不同。

## 数据

- 来源：Breakfast Actions 官方 15 fps QVGA 视频包 `BreakfastII_15fps_qvga_sync.tar.gz`，Google Drive 文件 id `1jgSoof1AatiDRpGY091qd4TEKF-BUt6I`（Hugging Face `Serrelab/breakfast-actions` 的 README 列出的链接）。大小 3,930,212,562 字节，sha256 `6d1cf94c225c3edeacf10116a34669f7e688dd89e1525422950b478383c0a420`。
- 子集：`repro/smoke/make_subset.py` 从 `code/gpu-67/data/breakfast/annotation/` 的 train/val 标注里，按类别排序后用 `random.Random(0)` 每类取 32 个训练视频、2 个验证视频，共 320 + 20 个。结果是 `repro/smoke/subset_{train,val}.json` 和 `subset_members.txt`。子集视频打包的 `subset.tar` sha256 为 `9cf68f81d2e1e6a4b3905bc5a08309f66418e29aeae2095b98c7eedf26553901`。
- 抽帧：`repro/smoke/extract_frames.sh`，与 `code/gpu-67/data/extract_frames.py` 相同的 ffmpeg 设置（10 fps，高 256）。

## 权重

| 文件 | 来源 | sha256 |
|---|---|---|
| `eva_vit_g.pth` | LAVIS 官方 URL | `99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f` |
| `instruct_blip_vicuna7b_trimmed.pth` | LAVIS 官方 URL | `6b9553383527466c1382259a3fc97b6d643f72b1ecaa37bf7c4711de0059b8ea` |
| Vicuna-7B v1.1 | Hugging Face `lmsys/vicuna-7b-v1.1`，revision `694d39416b1744d939760f5257c4bb08b2fae400`，经 hf-mirror.com | 各机器副本逐文件 sha256 一致 |
| bert-base-uncased | Hugging Face，revision `86b5e0934494bd15c9632b12f734a8a67f723594` | — |

## 传输方式

GPU 机器访问不了 Google Drive 和 GCS。视频包和两个 `.pth` 先下载到 CloudLab 节点 `c220g2-011309`，校验 sha256 后切成 8 MB 的分片，用一个临时的、带随机路径的 `python -m http.server` **经公网**传到 gpu-67 和 gpu-68，没有私有网络可用。传完后已关闭该服务，删除分片目录，并在每台机器上重新校验 sha256。gpu-68 → gpu-138 走校园内网 rsync。

## 环境

新建 conda 环境（Python 3.10.22），完整列表见 `repro/smoke/pip_freeze_gpu67.txt`，主要版本：torch 2.5.1+cu124、triton 3.1.0、native-sparse-attention-pytorch 0.2.2、transformers 4.46.3、numpy 1.26.4。

遇到的问题：

- 机器上的 `~/.local` 里装了别的包，conda 环境默认能看到它们，pip 因此跳过依赖、`pip freeze` 也会列出它们。环境用 `PYTHONNOUSERSITE=1` 重装并以此运行；`pip check` 只剩 `decord 0.6.0 is not supported on this platform`，不影响运行。
- `environs` 15.3.1 要求 Python ≥ 3.11，用 15.2.0；另需 `psutil`。
- `train.py` 把 `_malmm` 后缀又加了一次（`Config.build_model_config` 已经加过），注册表里找不到 `blip2_vicuna_instruct_malmm_malmm`。这个问题在原始快照 `6b60b38` 里就有，已在 `d54acf9` 修复。

## 命令

`repro/smoke/smoke.sh`（gpu-67 上的副本，`S` 为工作目录）。用了 `run_scripts/breakfast/train.sh` 中模型会读取的选项，单卡、1 个 epoch，没用其中 webdataset/缓存相关的选项：

```
GPU=1 PORT=34677 scripts/smoke.sh > runs/smoke_fixed.log 2>&1
```

主要设置：`vit_precision fp16`、`freeze_vit True`、`memory_bank_length 20`、`num_frames 100`、`use_triton_kernel True`、`init_lr 1e-4`、`max_epoch 1`、`batch_size_train 1`、`accum_grad_iters 8`、amp。配置里 `warmup_steps` 为 1000，所以 320 步结束时学习率只到约 3.2e-5。

启动前两次（间隔 60 s）确认该 GPU 显存 ≤ 10 MiB、利用率 0、没有任何进程；运行期间 GPU 1 上只有这一个进程。

## 失败的尝试

前三次启动都在几秒内退出，没有和别人共用 GPU：缺 `psutil`（gpu-68）、缺 `run.prefix`（gpu-67）、上面的 `_malmm` 重复后缀（gpu-68）。
