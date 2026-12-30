# 修复记录与仍未解决的问题

下面列出的 `code/gpu-67/` 代码问题已经修好，并在 CPU 上测试过；没有解决的列在文末。GPU 上只做过一次 320 步的冒烟训练（`docs/smoke_run.md`），**没有正式训练过**：论文 Table 2–8 仍未复现，所有论文数值继续标为 `未验证`。修复改变了前向计算，旧 checkpoint 不能沿用，需要重训。

修复分三次提交（冒烟训练时又发现一处，在 `d54acf9` 修复，列在下一节表末）：`d4e2d35` 处理运行时错误，`6acadb8` 修好了“`6acadb8` 的修复”一节中的机制，第三次提交按作者的决定处理了原来列为未解决的问题（下一节）。原始快照在首个提交 `6b60b38`。下文的“原位置”是 `6b60b38` 中的行号，其他行号指当前代码；没有写目录的文件都在 `code/gpu-67/lavis/models/blip2_models/` 下。

## 已修复

### 第三次提交：原来未解决的问题

本节的“原位置”是 `6acadb8` 中的行号。

| 问题 | 原位置 | 现在的做法 | 测试 |
|---|---|---|---|
| 查询看不到当前帧的问题文本，处理文本的 Q-Former 权重梯度恒为 0 | `Qformer.py:202`、`:660`，`blip2_vicuna_instruct.py:171` 等 5 处 mask、4 处 `[:, :query_tokens.size(1)]` | 按作者的选择，把文本放到查询之前（`Qformer.py:1123`、`:663`）。自注意力仍是因果的，所以查询能读到当前帧的问题，带缓存的解码和 Triton 路径照常可用。mask 和取查询输出的下标随之改为 `[文本, 查询]` 和 `[:, -query_tokens.size(1):]`。memory bank 存的是每帧完整的 `[文本, 查询]` 序列，不用改。`BertLMHeadModel`（BLIP-2 第一阶段的文本生成，`Qformer.generate`）保持查询在前：那里的文本是要生成的输出，必须读到查询；视频模型不用它 | `test_queries_read_the_question_of_their_frame`、`test_the_text_branch_is_trained`、`test_text_padding_of_earlier_frames_stays_hidden`、`test_language_model_head_decodes_with_a_cache` |
| 训练时选块随机性太大：打分经 sigmoid 落在 0–1，加 Gumbel 噪声后两个块被选中的几率最多差约 2.7 倍 | `my_nsa.py:271` | 按作者的选择，打分先乘一个可学习的系数 `score_scale` 再加噪声（`my_nsa.py:181`、`:244`），训练（Gumbel）和推理（硬 top-n）用同一个乘过的分数。系数初始为 1，第 0 步与 `6acadb8` 完全相同：同样的权重和随机种子下，训练和推理模式的输出差、梯度差都是 0。原有的可学习温度不能代替它，因为温度同时除打分和噪声，不改变选中哪些块 | `test_score_scale_trains_and_sharpens_the_selection`、`test_qformer_weights_after_loading_bert` |
| 系数变大后，softmax 把其余候选块都舍入成同一个 0，top-n 在它们之间任意挑（加系数后才会出现） | `my_nsa.py:278` | 按加噪声后的分数排序，不再按 softmax 后的概率（`my_nsa.py:252`）。噪声和以前一样直接加在分数上，删掉了只在这里用的 `gumbel_softmax_sample` 和它的测试 `test_gumbel_softmax_forward_and_grad` | `test_score_scale_trains_and_sharpens_the_selection` |
| `train.py --profile` 不写出任何结果 | `train.py:270` | 每次模型前向时调用 `prof.step()`（`train.py:225`） | 无，GPU 上 `未验证` |
| `train.py` 的 `--compile`、`--use-fsdp`、`--gradient-checkpointing`、`--quantize`、`--sdp-attention`、`--find-unused-parameters` 不起作用 | `train.py:50-77`、`:145-171` | 删除这些参数，以及只服务于它们的 `--compile-mode`、`--fsdp-strategy` 和相应的打印、`job_id` 后缀。传入它们现在会被 argparse 拒绝 | 无 |
| `run_scripts/train_optimized.sh` 引用的配置文件不存在 | `run_scripts/train_optimized.sh` | 删除；请用 `run_scripts/lvu/train_optimized.sh` 或 `run_scripts/breakfast/train_optimized.sh` | 无 |
| 单张图片输入因变量未定义而报错 | `blip2_vicuna_instruct.py:150`、`:366` | `forward` 和 `generate` 收到非视频输入时报出说明输入形状的 `ValueError` | `test_an_image_input_is_refused` |
| `train.py` 又给模型名加了一次 `_malmm`（`Config.build_model_config` 已经加过），注册表里找不到 `blip2_vicuna_instruct_malmm_malmm`，建模型时报 `NoneType` 错误。原始快照 `6b60b38` 里就有 | `train.py:225` | 删掉这一行（`d54acf9`） | GPU 冒烟训练（`docs/smoke_run.md`） |

新加的测试在 `6acadb8` 的代码上都会失败：把本次的测试文件放到旧代码上运行，22 项中这 6 项失败（3 个 FAIL、3 个 ERROR），其余通过。

文本放到查询之前后，文本的 padding 夹在文本和查询之间。这种 padding 现在 Triton 路径也支持（见“什么时候用 Triton”）。LVU 和 Breakfast 每个任务只有一句固定的问题，没有 padding。最后一层文本的前馈层仍然没有梯度：它的输出不交给语言模型，原版 InstructBLIP 也是这样。

### `6acadb8` 的修复

| 问题 | 原位置 | 现在的做法 | 测试 |
|---|---|---|---|
| 给块打分的两个 MLP（`block_representation_mlp`、`importance_score_function`）没有梯度，学不会选块 | `my_nsa.py:232`、`:834-866` | 每个选中的块带一个缩放系数，前向恒为 1，反向把梯度传给打分 MLP（`my_nsa.py:282`、`:73`）。`use_diff_topk` 默认改为 `True` | `test_every_parameter_is_trained`、`test_gates_are_soft_attention_weights`、`test_diff_topk_changes_the_gradient_only` |
| 一个 token 可以选中它之后的块 | `my_nsa.py:808-810` | 未来的块和全是 padding 的块不能被选中（`my_nsa.py:265`） | `test_no_token_sees_the_future` |
| `FrameAwareEmbedding` 的结果算完就被丢弃 | `Qformer.py:183-189` | 结果从 768 维投影回 1408 维，加到视觉特征上（`Qformer.py:148`），cross-attention 的权重形状不变。投影从零初始化，所以训练从原来的视觉特征开始 | `test_frame_aware_embedding_reaches_the_queries` |
| Q-Former 的 query memory bank 从未运行 | `blip2.py:521-529` | 自注意力改用 `MBSparseAttention`（`blip2.py:47`）：前面各帧的输入作为更早的 token 参与注意力，帧数超过 `memory_bank_length` 时按 MA-LMM 的方法合并相邻帧。每段视频开始时清空 | `test_frames_form_one_causal_sequence`、`test_every_call_starts_a_new_video` |
| 带缓存的解码与完整前向结果不同，多头时直接报错 | `my_nsa.py:406-622` | 删除单独的 `forward_inference`。完整前向、带缓存的解码和 memory bank 共用同一个 `forward`（`my_nsa.py:285`） | `test_cached_and_context_calls_match_the_full_forward`、`test_language_model_head_decodes_with_a_cache` |
| RoPE 频率全部被设为 1，位置编码每 6.28 个 token 重复一次（本次新发现） | `Qformer.py:1162` | 保留 RoPE 本来的频率 | `test_qformer_weights_after_loading_bert` |
| 稀疏自注意力收不到 padding mask（本次新发现） | `Qformer.py:808-812` | mask 传给三条注意力路径（`Qformer.py:564`）。原来只有误选未来的块时才会看到 padding；memory bank 生效后，后面的帧会看到前面各帧的 padding，所以必须屏蔽 | `test_padding_is_never_attended_to`、`test_text_padding_of_earlier_frames_stays_hidden` |
| tokenizer 的路径写死为 `/mnt/SSD_4TB/zechuan/bert-base-uncased`，换机器后模型无法构造（本次新发现） | `blip2.py:304` | 恢复上游的 `bert-base-uncased`（`blip2.py:77`） | `VideoModelTests` 的 4 项测试 |

修复前后在小模型上的实测（双精度，固定随机种子，参数取随机值）：

| 量 | 修复前（`d4e2d35`） | 现在 |
|---|---|---|
| 打分 MLP 的最大梯度，默认设置 | 0 | 1.15e-05 |
| 改动第 25 个及以后的 token，前 24 个输出的最大变化 | 0.246 | 0 |
| 逐 token 解码与完整前向的最大差，4 个头 | 报错 | 2.2e-16 |
| `FrameAwareEmbedding` 的输出与 1408 维输入的最大差 | 0 | 1.21 |
| 只改动第 1 帧，第 2 帧查询输出的最大变化 | 0 | 3.25e-05 |

在旧代码里打开 `use_diff_topk` 不解决第一个问题：只有一个候选块时梯度仍是 0，有多个时也只有 1e-07 左右。

### 上一次提交 `d4e2d35` 的修复

| 修复 | 原位置 | 现状 |
|---|---|---|
| cross-attention 忽略 encoder mask | `blip2.py:134` | 有效。memory bank 不再改动 cross-attention，它直接使用原来的 `BertSelfAttention`，其中本来就会加 mask。测试：`test_cross_attention_keeps_the_encoder_mask` |
| `generate` 传入的 mask 只有当前帧的长度 | `blip2_vicuna_instruct.py:433` | 有效。测试：`test_every_call_starts_a_new_video` |
| `use_triton_kernel` 写死为 `True` | `Qformer.py:746` | 有效，可用 `model.use_triton_kernel` 设置。缺少依赖时，现在构造模型就会报错 |
| 跳过 FrameAware 和视觉-文本对齐中被丢弃的计算 | `Qformer.py:57-190`、`:1522` | 已被取代：前者现在真正生效，后者已删除 |
| CPU 测试和依赖列表 | `repro/` | 从 6 项扩展到 20 项。其中 2 项断言的是旧行为（FrameAware 原样返回输入、对齐模块被跳过），已替换 |

## 删除的代码

| 代码 | 原因 |
|---|---|
| `InstructBLIPPretrainedIntegration` | 需要 `instruction_embeds`，没有代码传入 |
| `FrameAwareQueryEmbedding` | 创建后从未调用 |
| `VisualTextAlignmentMechanism` | 只有视觉和文本序列恰好等长时才使用它的结果，视频输入通常不等长 |
| flex attention 分支、`kv_heads`、`to_strategy_combine` | Q-Former 不使用，其中 `kv_heads` 一设置就报错 |

仓库里没有材料说明前三个模块应该怎样接入，所以没有猜测接法。`MemoryProfiler` 是争议点 1 的证据，予以保留，但仍然没有代码调用它。

## 什么时候用 Triton

“选中的块”这条路径有 PyTorch 和 Triton 两种实现，其余部分只有 PyTorch 实现。`use_triton_kernel=True`（默认）时，因果注意力里至少有一个可选块的调用都走 Triton：训练和评测、带缓存或 memory bank 的调用、有 padding 的调用都包括在内（`my_nsa.py:327-336`）。`use_triton_kernel=False`、非因果，或还没有可选的块时，走 PyTorch。

kernel 是 `native-sparse-attention-pytorch==0.2.2`（MIT 许可，lucidrains）里的 `triton_native_sparse_attention.py`，复制到 `code/gpu-67/lavis/models/blip2_models/` 后只改了三处，文件头列出了改动，改动处都标了 `FA-QFormer:`：

| 原来不支持 | 现在 |
|---|---|
| 查询偏移（缓存、memory bank：查询是最后 n 个位置） | 支持。kernel 要求偏移是 16 的倍数，`native_sparse_attend` 在前面补上全零的查询行，算完再去掉 |
| token mask（padding，包括左侧和中间的 padding） | 支持。padding 的 key 在 q·k 上加 -1e6；整行都是 padding 的查询也不会出现 NaN |
| 选块的 gates | 支持。与 PyTorch 路径相同，每个选中块的分数加上 log g；反向传播给出 dL/dg = Σ dS/g。没有用 kernel 原有的 `sel_scale` |

0.2.2 的 kernel 只能用 `sel_scale` 把系数乘在 q·k 上。这样得到的梯度在 q·k 接近 0 时消失，在 q·k 为负时方向相反，在下面的小任务上大多学不会选块，所以以前训练不用 Triton。

现在只需要 triton（测试用的是 3.1.0），不再需要 `native-sparse-attention-pytorch`。没有安装 triton 时，构造模型会报错并给出提示；加上 `model.use_triton_kernel False` 就能运行。

## 旧 checkpoint 与重训

- 评测旧 checkpoint 请用 `6b60b38` 的代码。新代码也能加载它们，但前向已经不同，所以会打印警告。
- 重训仍从 InstructBLIP 的预训练权重开始，这些权重的形状没有变。第三次提交新增的 `score_scale` 不在这些权重里，从 1 开始。
- 文本和查询的顺序在第三次提交中改变，用 `6acadb8` 训练的 checkpoint（目前没有）也不能沿用。
- 重训不会覆盖或续训旧 checkpoint：`train.py` 把输出目录从 `…_vicuna7b/` 改为 `…_vicuna7b_fixed/`，`run_scripts/lvu/train_optimized.sh` 和 `run_scripts/breakfast/train_optimized.sh` 的自动续训也只在新目录里找。`run_scripts/msvd/train_qa.sh` 里指向旧 checkpoint 的 `run.resume_ckpt_path` 已注释掉。

## 验证

环境是 CloudLab 主机 `c220g2-011309` 的 CPU，Python 3.12，torch 2.5.1。以下结果都由修复者自己运行得到，没有经过独立复核。

```bash
pip install -r repro/requirements-cpu-test.txt
python3 repro/tests/test_sparse_attention.py -v
python3 repro/tests/kernel_fp32_check.py -v    # 另需 triton==3.1.0；kernel 改为 fp32，约 80 分钟
OMP_NUM_THREADS=2 python3 repro/toy_block_selection.py add 0 2000    # 梯度方式、随机种子、步数
```

- **单元测试**：第三次提交后共 22 项，全部通过，环境里只装了 `repro/requirements-cpu-test.txt` 中的包（`c220g2-011309`，Python 3.12.3，torch 2.5.1+cpu，transformers 4.46.3）。输出的最后两行：

  ```
  Ran 22 tests in 7.252s
  OK
  ```

  `6acadb8` 时是 20 项：本次删掉 1 项（被删函数的测试），新增 3 项，2 项按新的顺序改写。
- **测试能否发现错误**（`6acadb8` 时）：把 21 个错误逐个放回代码（例如允许选未来的块、不清空 memory bank），每次都有测试失败。
- **Triton**：装了 triton 3.1.0 后，单元测试共 27 项，多出的 5 项（`TritonKernelTests`）在 CPU 上由 Triton 自带的解释器运行 kernel，全部通过，约 87 分钟。输出的最后两行：

  ```
  Ran 27 tests in 5196.399s
  OK
  ```

  这 5 项把 kernel 与 PyTorch 路径对照，比较输出、输入和所有参数的梯度，以及 gates 的梯度。覆盖的情况：有无查询偏移（包括偏移不是 16 的倍数和只有 1 个查询）；左侧、右侧、中间的 padding；没有 gates（推理）、训练时的直通 gates、随机的 gates；Q-Former 的尺寸（12 个头，每头 64 维，选 4 块，每块 16 个 token，前面有 19 帧、每帧 75 个 token 的 memory bank，共 1500 个 token）。kernel 用 fp16 计算，所以容差是相对误差 2e-2，实测最大为 1.8e-2（24 个查询，前面有 40 个 token）。`kernel_fp32_check.py` 把 kernel 里的 fp16 改成 fp32 后重跑这 5 项，容差 1e-4，全部通过（`Ran 5 tests in 4677.335s`，`OK`），实测最大为 3.0e-05。gates 梯度的两种情况分别为 1.0e-06 和 5.2e-07。GPU 上的结果见 `docs/smoke_run.md`。
- **完整尺寸的 Q-Former**（12 层，768 维，32 个查询，20 帧，memory bank 10，真实 BERT 权重，随机视觉输入）：修复前，两个打分 MLP 的 120 个参数张量梯度全部为 0；现在全部不为 0。
- **多进程训练**：小模型用 2 个进程和 runner 的 DDP 设置训练 3 步，能正常运行，之后两个进程的参数完全相同。
- **输出目录**：用假的 `torchrun` 运行 11 个训练脚本（不含经调试器启动的 `breakfast/train_debug.sh`），执行真实的 `train.py`，到读取数据前为止。它们全部写入新目录，没有改动旧 checkpoint；两个自动续训脚本再次运行时能找到自己的 checkpoint。
- **能否学会选块**：见下表。

仓库里只有单元测试、Triton 基准、冒烟训练和选块小任务的脚本。其余各项和上面的“修复前后”表用的是临时脚本，没有放进仓库。

小任务是：最后一个 token 指定前面 8 个块中的一个，模型要答出那个块的标签。模型只能通过选块看到它们，4 个头各选一块。随机选块时正确率约为 0.47，选对块的头约占 0.125。训练 2000 步后：

| 打分 MLP 的梯度 | 正确率，2 线程，种子 0–4 | 正确率，1 线程，种子 0–4 |
|---|---|---|
| 没有梯度（原训练脚本的设置） | 0.540、0.499、0.470、0.544、0.451 | 与 2 线程相同 |
| 乘在 q·k 上（0.2.2 版 Triton 唯一支持的方式） | 0.553、0.498、0.512、0.512、0.672 | 0.804、0.493、0.491、0.473、0.601 |
| 缩放注意力权重（现在的做法） | 0.779、0.993、0.991、0.959、0.990 | 0.721、0.952、0.990、0.959、0.995 |

选对块的头，没有梯度时占 0.12–0.14，与随机相同；现在占 0.27–0.74。线程数相同时结果可以重复，换线程数后舍入误差不同，训练结果也会变。10 组对比里有 1 组（1 线程、种子 0）是乘在 q·k 上更好。

这个任务只说明打分 MLP 现在能学会选块，不能说明真实视频上的精度。

## 没有解决的问题

| 问题 | 说明 | 怎样解决 |
|---|---|---|
| 不开 memory bank 时选块不起作用 | 32 个查询、块大小 16，每个查询最多有一个候选块 | 现有训练脚本都开了 memory bank，不受影响 |
| 结果会随同一批次中最长的文本略有变化 | padding 不会被看到，但仍占位置编号。文本放到查询之前后，不开 memory bank 时查询的位置编号也受影响。LVU 和 Breakfast 的问题固定，没有这个影响 | 问答任务评测时把批次大小设为 1，就没有 padding |
| 没有 GPU 和真实视频上的精度 | 只做了几百步的冒烟训练（`docs/smoke_run.md`），精度没有测 | 重训并评测 |
| 缺少 HourVideo、基线、profiling 输出、Table 8 统计、原环境和原始视频 | 无法复现 Table 2–8，也无法解释 `docs/findings.md` 中的六个争议点 | 由作者提供 |

原快照中还有几个不影响视频训练和评测的小问题，没有改：

- `predict_class` 不使用 `FrameAwareEmbedding` 和视觉 memory bank。仓库里没有任务调用它。
- `Qformer.generate` 每生成一个 token 都会重新计算整个序列，结果正确但较慢。视频模型不用它。
- DDP 的 `find_unused_parameters` 固定为 `True`（`lavis/runners/runner_base.py:105`）。

原来的 `--profile` 不会写出任何结果，因此争议点 1 的显存和速度数字不可能来自原代码的这个开关。
