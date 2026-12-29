# 修复记录与仍不可修复项

本次修复于 2026-12-29 应用在 `code/gpu-67/` 的归档快照上；原始远端文件未修改，原始快照仍可从本仓库首个提交 `6b60b38` 查看。修复目标是**消除确定性的运行时/实现错误、去掉会被丢弃的无效计算、提供可验证的 CPU 测试入口**，不是也不等于恢复论文表格。

## 已修复

| 修复项 | 文件与位置 | 说明 | 验证 |
|---|---|---|---|
| FrameAwareEmbedding 无效计算 | `code/gpu-67/lavis/models/blip2_models/Qformer.py:107-116` | 原代码在 `visual_dim(1408) != hidden_size(768)` 时仍完整执行投影、帧位置编码、时序 MLP、帧间注意力和融合门，最后却 `return visual_embeds`。改为提前返回原输入，输出完全不变，但不再浪费显存/算力 | 测试断言输出与输入同对象且内部模块 hook 调用次数为 0 |
| 跳过未被使用的视觉-文本对齐计算 | `code/gpu-67/lavis/models/blip2_models/Qformer.py:1511-1538` | 原代码无条件运行 `VisualTextAlignmentMechanism`，但只有视觉/文本序列长度相等时才把结果融合进主路径；序列长度不等时（常规视频输入）计算全部丢弃。改为仅在长度相等时调用，主路径输出不变 | 小模型 BertModel 与修复前输出 `max_abs_diff = 0.0`；测试 hook 验证不等长时未调用 |
| 跨注意力 mask 被忽略 | `code/gpu-67/lavis/models/blip2_models/blip2.py:134-140` | `MBBertSelfAttention.forward` 原条件 `attention_mask is not None and not is_cross_attention` 导致所有 cross-attention 完全忽略 encoder attention mask。改为 cross-attention 也加 mask，self-attention 的 query memory bank 分支保留 | 单元测试：给 encoder token 0 设大负 mask 并改变其值，输出保持接近相等；未修复前会随被 mask token 改变 |
| Generate 内存库 mask 长度错误 | `code/gpu-67/lavis/models/blip2_models/blip2_vicuna_instruct.py:429-441` | 生成时 `encoder_hidden_states` 是 `(t+1)*N` 个 token，但传入的 `encoder_attention_mask=image_atts` 只有当前帧 `N` 个 token；与跨注意力 mask 修复配套，构造与内存库 token 数一致的 all-ones mask | 语法检查通过；未在完整视觉模型上运行端到端生成（`未验证`） |
| Triton kernel 可配置与明确报错 | `my_nsa.py:868-880`、`Qformer.py:736-737`、`blip2.py:319-327`、`blip2_vicuna_instruct.py:43,63-66,867-868,899-902` | 原来 `Qformer.py` 硬编码 `use_triton_kernel=True`；现在默认仍为 `True`（保持原行为），但支持通过 `model.use_triton_kernel=False` 走已有 PyTorch 分支，便于无 Triton 环境检查/调试。缺失包时给出明确安装提示 | CPU 测试使用 `use_triton_kernel=False` 通过 |
| 固定测试依赖与测试入口 | `repro/requirements-cpu-test.txt`、`repro/tests/test_sparse_attention.py` | 提供 CPU fallback 可复现测试环境；按 checkpoint 日期（2025-06-28）匹配的 `native-sparse-attention-pytorch==0.2.2`（2025-06-11 发布）写在备注中，供 GPU/Triton 环境参考 | 在 `c220g2-011309` 上 6 项测试全部通过 |

### 验证命令与结果

在远端 CPU bench 主机 `c220g2-011309` 的 `/data/gaoy31/faq_repro_test/` 上安装 `repro/requirements-cpu-test.txt` 对应依赖后运行：

```bash
PYTHONPATH=/data/gaoy31/faq_repro_test/deps \
  python3 repro/tests/test_sparse_attention.py -v
```

结果：`6 tests, OK`。覆盖：

- `gumbel_softmax_sample` 前向形状、行和、hard/soft 模式与梯度有限性；
- `SparseAttention` 的 PyTorch fallback 在 train/eval 下前向输出形状、有限性及 `gate_mlps` 梯度非零；
- `use_diff_topk=False/True` 在 eval 下输出完全一致；
- `FrameAwareEmbedding` 对 1408→hidden 情况返回原输入且不触发内部计算；
- 小配置 `BertModel` 前向输出有限且不等长对齐被跳过；
- `MBBertSelfAttention` 跨注意力 mask 生效。

另做了一次原版与修复版小配置 `BertModel` 数值对比（保存原版 state_dict，修复版严格加载同一权重和输入）：`max_abs_diff_vs_orig = 0.0`。该对比只覆盖 CPU fallback 的小模型，不等价于完整 7B 模型或论文实验复现。

## 仍不能通过“修代码”解决的问题

| 问题 | 证据 | 影响 |
|---|---|---|
| 重要性打分 MLP 实际收不到梯度 | `my_nsa.py:834-866` 默认 `use_diff_topk=False`，Gumbel 权重不进入注意力；即使设 `True`，`:815-817` 用 `masked_fill(-finfo.max)` 后做 softmax 饱和，梯度为 0，且 `native_sparse_attention_pytorch==0.2.2` 的 Triton kernel 要求 `sel_scale == 1.`（非 1 会触发断言） | 现有 checkpoint 训练时 `block_representation_mlp` / `importance_score_function` 未获有效梯度；若要真正学习需要改训练算法并重新训练，无法靠事后改代码修复已有权重 |
| `FrameAwareEmbedding` 在真实维度配置下仍是无效模块 | 视觉编码器输出 1408，Q-Former hidden 768，交叉注意力层权重按 `encoder_width=1408` 构造；原实现最终丢弃 768 维帧感知结果，直接返回 1408 维输入 | 本次只去掉被丢弃的计算，保持输出完全一致；若论文声称帧感知模块生效，需要修改交叉注意力输入维度或增加反投影并重新训练 |
| Q-Former 自注意力 memory bank 被绕过 | `blip2.py:521-529` 的 `apply_memory_bank` 只替换 `BertSelfAttention`；自注意力已改为 `SparseAttention`，于是带 `query_memory_bank` 逻辑的 `MBBertSelfAttention` 仅用于 cross-attention，其 non-cross 分支不会执行 | 原 MA-LMM 的 Q-Former 跨帧 query memory 机制在 FA-QFormer 代码中实际未运行；是否设计如此需作者确认，改动会改变模型语义 |
| 缓存推理路径与常规 forward 不一致 | `my_nsa.py:406-622` 的 `forward_inference` 仍用旧版 `csim` 选块和 `to_strategy_combine` 门控，与 `forward` 的 `importance_score_function` + `gate_mlps` 不同 | 主训练/评测（`past_key_values=None`）走常规 forward，不受影响；若使用 KV cache 解码会得到不同模型语义，本次未改以免引入更大偏差 |
| 其他死代码/未使用模块 | `InstructBLIPPretrainedIntegration` 需要 `instruction_embeds`，仓库内未传入；`FrameAwareQueryEmbedding` 未被调用；`MemoryProfiler` 未调用 | checkpoint 保存了这些参数，但它们不影响当前主前向；不能据此声称对应机制已生效 |
| 缺失的核心复现材料 | HourVideo 数据/脚本/模型、Table 2–5 基线实现、profiling 原始输出、Table 8 统计、原环境 `test1`/pip freeze、原始视频与抽帧、除 LVU genre/Breakfast 外的 checkpoint | 无法复现论文核心表格或解释六个数据矛盾；需要作者提供 |

## 结论

本次修复后，代码在 CPU fallback 下可进行核心稀疏注意力与 Q-Former 前向的确定性检查，并修正了几处明确的 mask/无效计算问题；但**距离复现论文 Table 2–8 仍然很远**，因为关键训练机制（可微块选择、帧感知、query memory bank）要么实际未生效、要么需要重新训练，且 HourVideo、基线、profiling 和原始环境均缺失。现有报告中的数值仍应视为 `未验证`。
