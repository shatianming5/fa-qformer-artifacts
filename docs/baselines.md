# Q-Former 注意力基线

每层 Q-Former 自注意力用哪种实现，由一个配置键决定：`model.qformer_attn_type`。在代码里对应 `Blip2VicunaInstruct_MALMM(qformer_attn_type=...)` 和 `init_Qformer(..., qformer_attn_type=...)`。
默认值 `fa_qformer` 和改动前一样构建 `my_nsa.SparseAttention`，所以已有的配置行为不变。

| 取值 | 类（`lavis/models/blip2_models/qformer_baselines.py`） | 来源 | 版本 | 许可证 |
|---|---|---|---|---|
| `fa_qformer`（默认） | `my_nsa.SparseAttention` | 本仓库 | - | - |
| `dense` | `DenseAttention` | `Qformer.BertSelfAttention`（LAVIS） | 本仓库 | BSD-3-Clause |
| `performer` | `PerformerAttention` | `performer_pytorch.FastAttention`，github.com/lucidrains/performer-pytorch | pip `performer-pytorch==1.1.4`（仓库 fc8b784） | MIT |
| `longformer` | `LongformerAttention` | `transformers.models.longformer.modeling_longformer.LongformerSelfAttention` | `transformers==4.46.3` | Apache-2.0 |
| `seer` | `SeerAttention` | github.com/microsoft/SeerAttention 的 `seer_attn/prefill_sparse`（门控在 `attn_gate.py`，训练在 `seer_attn/prefill_sparse/llama`） | d7f434b | MIT |
| `mminference` | `MMInferenceAttention` | 只有论文：Li et al., MMInference, ICML 2025, arXiv:2504.16083（Algorithm 1、附录 C）；Vertical-Slash 参照 github.com/microsoft/MInference 的 `vertical_and_slash_kernel` | MInference eaa226e | MIT（MInference） |
| 上游 MA-LMM | 独立代码树 | github.com/boheumd/MA-LMM | ffe9fa9 | MIT |

上游 MA-LMM 不是开关的一个取值。它就是原样的上游代码，用 `repro/bench/efficiency.py --code-dir <clone> --attn upstream` 运行。

新增依赖只有 `performer-pytorch`，以及它导入的 `axial-positional-embedding==0.2.1`。安装命令：
`pip install --no-deps performer-pytorch==1.1.4 axial-positional-embedding==0.2.1`。
两个包都是在 CloudLab 上从 pypi.org 下载的，sha256 与 PyPI 列出的一致：
- `performer_pytorch-1.1.4-py3-none-any.whl`：`8c27835741950c7b5f39d8f98056416b752c4bce9426c4c4c4b9757ba7c55fc7`
- `axial_positional_embedding-0.2.1.tar.gz`：`2f9fe133b454474976db2b8481b0872637f9ff144d205246f05ddd19bd8ff8f3`

装好的目录原样拷到了 GPU 机器上，因为 gpu-67 配置的 Tsinghua 镜像没有 axial-positional-embedding。

## 公共接口

每个类的接口都和 `SparseAttention` 一样：`forward(inp, cache=None, context=None, mask=None, return_cache=False)`。
- `context` 是 query memory bank 里的前几帧。`mask` 对 `context + inp` 中的真实 token 为 True。
- memory bank（`blip2.MemoryBank`，即原来 `MBSparseAttention` 的代码，现在各类共用）由 `apply_memory_bank` 套到每个类上。长度相同（20），同样存放 detach 后的帧，相似帧的合并方式也相同。
- q/k/v 投影沿用 BERT 的名字 `query` / `key` / `value`，所以 BERT 和 InstructBLIP 的权重都能加载进去。
- 所有类都不带输出投影，后面接的是 `BertSelfOutput`，和 FA-QFormer 一样。
- 除 Longformer 外，掩码在 [bank, 当前帧] 上都是因果的，和 FA-QFormer（`causal=True`）相同。
- 几个稀疏基线每个 query 读到的 key 数大致相同，约 128 个：Seer 是 4 块 × 32，MMInference 的预算是 128。FA-QFormer 读 4 × 16 个选中的 key 加 32 个窗口 key，再加全部压缩块。

## 与原方法的差异

Dense
- 就是 `BertSelfAttention`。bank 的 key/value 作为 `past_key_value` 传入，因果掩码和 padding 掩码作为 -10000 的加性掩码。

Performer
- `FastAttention(dim_head, causal=True)`，用包里的默认设置：nb_features = d ln d，softmax 核，训练时不重抽特征（重抽在 `performer_pytorch.Performer` 里，这里没用到）。
- 因果前缀和要求 query 数等于 key 数，所以 bank 里的 token 也算 query，算完把它们的输出丢掉。
- padding：和 `performer_pytorch.SelfAttention` 一样，只把 padding token 的 value 置零。它们的 key 仍留在归一化项里，这是包本身的行为。
- 包里会把 key 特征除以所有 key 上的最大值，再加 eps = 1e-4。后面的 key 抬高这个最大值时，eps 会让它稍微改变前面的输出。测试里一个远大于其他 token 的 token，让前面的输出最多变了 0.53。去掉 eps 后，前缀和严格因果（`test_no_token_sees_the_future`）。
- 没有 CUDA 因果 kernel。没装 `fast_transformers` 时，包会退回非 CUDA 的前缀和，这里就是这种情况，测速测的也是这条路径。
- 不支持帧内的缓存解码。只有 Q-Former 的 LM head 会用到缓存解码，视频模型从不调用它。

Longformer
- 窗口 64，即每侧 32 个 key，和 FA-QFormer 的滑动窗口相同。输入补齐到窗口的整数倍。
- 每帧的第一个 token 做全局注意力。这个 token 是问题的 [CLS]，因为文本排在 query 前面。
- 双向：transformers 的实现没有因果模式。
- 加载 BERT 权重时，全局投影（`query_global` 等）初始化为局部投影的拷贝，和 Longformer 从 RoBERTa 转换时的做法相同。
- bank 里 token 的输出也会计算，算完丢掉。

SeerAttention
- 门控用 `attn_gate.py` 里的 `Qavg_Kmaxminavg`：每块取 Q 的均值，以及 K 的最大值、最小值和均值；每个 head 对每种池化结果各有一个线性层（隐藏维 128，正态初始化，std 0.02）；分数 = q·k / sqrt(128)。
- 块大小 32（官方 kernel 里最小的一档），每个 query 块选 top-4 块，块级因果。
- 训练：注意力是稠密的。门控用 `KLDivLoss` 去拟合按块最大池化、再按行归一化的注意力图，和官方的蒸馏方式相同。
  - 官方方法在冻结的模型上训练门控。这里模型本身也在训练，所以把门控的输入和蒸馏目标都 detach 了，门控不会反过来改变它学习的那个注意力。
  - 最后一帧（唯一有梯度的那一帧）的这项损失加到模型损失上（`aux_loss`）。
- 推理：选出 top-k 块后用带掩码的稠密注意力（SDPA），而不是 Triton 块稀疏 kernel。输出相同，速度不同。
- 去掉的部分：
  - 门控里的 RoPE：BERT 没有 RoPE。
  - `last_block_dense`：当前帧本来就是最后一块。
  - 前四分之一层用稠密注意力的设定。
- 门控池化时排除 padding token。
- 推理时门控对一个块里的所有 query 做池化，所以同一块中后面的 query 可能改变前面 query 选哪些块，和原方法一样。但任何 query 都读不到它后面的 key。

MMInference
- 没有公开代码。aka.ms/MMInference 指向 microsoft/MInference，而 MInference 在 eaa226e（所有分支都查过）没有 Grid head，也没有置换相关的代码，所以只能按论文实现。
- 每个 head 从三种模式里选一种，选法是离线按给定预算下的注意力召回率挑：
  - A-shape：前 budget/8 个 key 加局部窗口。
  - Vertical-Slash：按 MInference 的做法，用最后 64 个 query 估计注意力图，取最强的竖线和最强的斜线，并强制保留最前面的 key 和最近的斜线，和 `vertical_and_slash_kernel` 一样。
  - Grid：按 Algorithm 1，每个 head 在 {帧长/2, 帧长, 2 × 帧长} 中选步长，选的是最优相位平均注意力最高的那个；再取该步长下得分最高的几个相位，外加一个局部窗口。
- 校准：用前 20 次 eval 调用（一个视频，直到它的 bank 填满），校准期间是稠密注意力。选出的模式存在 buffer（`head_pattern`）里，随 checkpoint 一起保存。
- 训练是稠密的：MMInference 只改推理。
- 去掉的部分：
  - Q-boundary / 2D-boundary head 的置换：这只是为 kernel 重排顺序，用带掩码的稠密注意力时输出不变。
  - 模态边界的处理：Q-Former 的序列只有文本和 query，没有图像 token。
- 用带掩码的稠密注意力（SDPA）代替稀疏 kernel。输出相同，速度不同。
- 索引是用一帧里所有 query 估计的（和 MInference 的 last_q 一样），所以后面的 query 可能改变前面 query 读哪些 key。但任何 query 都读不到它后面的 key。

## 测试

`repro/tests/test_qformer_baselines.py`（CPU，约 3 s），包括：
- `test_output_shape_and_cache`
- `test_no_token_sees_the_future`
- `test_padding_is_never_attended_to`
- `test_memory_bank_is_the_earlier_part_of_one_sequence`
- `test_sparse_heads_cover_dense_at_a_full_budget`
- `test_sparse_inference_drops_keys`
- `test_longformer_window_and_global_tokens`
- `test_seer_gate_learns_from_the_attention_map`
- `VideoModelTests.test_default_is_fa_qformer`
- `VideoModelTests.test_every_baseline_loads_bert_trains_and_generates`

CloudLab（torch 2.5.1+cpu，transformers 4.46.3）上的结果：`Ran 10 tests in 3.400s OK`。原有的 `repro/tests/test_sparse_attention.py` 改动后重跑：`Ran 27 tests in 4947.516s OK`。
