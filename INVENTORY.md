# 材料清单

## 远端主机检索状态

| 主机 | 状态 | 项目路径 | 说明 |
|---|---|---|---|
| `gpu-67` | 可达 | `/mnt/SSD2_8TB/zechuan/working/MA-LMM` | 当前代码副本，约 9.7G，其中 4 个 checkpoint 约 10.25GB（十进制）；非权重文件已快照到 `code/gpu-67/` |
| `gpu-138` | 可达 | `/mnt/HDD_14TB/zechuan/MA_LLM/MA-LMM` | 旧版副本，约 6.9G；2 个 checkpoint 约 7.2GB；非权重文件已快照到 `code/gpu-138-legacy/` |
| `gpu-68` | 可达 | 未发现该项目 | 检索未命中 |
| `gpu-94` | 可达 | 未发现该项目 | 检索未命中 |
| `gpu-134`、`gpu-186`、`gpu.9` | 不可达 | 未检索 | connection refused |
| `gpu-183`、`gdpo-183` | 不可达 | 未检索 | publickey denied |
| `gpu-136`、`gpu-138pro` | 不可达 | 未检索 | connection closed |

## 已归档内容

| 类别 | 位置 | 说明 |
|---|---|---|
| 当前代码 | `code/gpu-67/` | MA-LMM 工作树快照，保留未跟踪的 `my_nsa.py`、`Qformer_old.py`、`tools/`、`run_scripts/*optimized*.sh` 等 |
| 旧版代码 | `code/gpu-138-legacy/` | 2025-05 左右的旧版本，可对照 `my_nsa.py` / `Qformer.py` 差异 |
| 数据标注 | `code/gpu-67/data/` | 从 gpu-67 git `HEAD` 恢复的标注（LVU、Breakfast、COIN、MSVD、MSRVTT、ActivityNet、YouCook2） |
| 训练/评测日志与结果 | `code/gpu-67/lavis/output/` | 非 `.pth` 文件，包括 `log.txt`、`config.yaml`、CSV 指标、`result/beam5/*.json` 等 |
| 全局日志 | `code/gpu-67/nohup.out`、`preprocess.log` | 训练输出与 LVU 预处理日志 |
| 旧版日志与结果 | `code/gpu-138-legacy/lavis/output/` | 旧版 Breakfast 训练日志与结果 JSON |
| 代码修改补丁 | `provenance/gpu-67-tracked-modifications.patch` | gpu-67 相对上游 `HEAD` 的已跟踪代码修改（排除 `data/` 等删除项） |

## 未找到或不存在的材料

| 请求项 | 结论 |
|---|---|
| HourVideo checkpoint / 数据 / 评测脚本 / 预测 JSON | 未找到 |
| LVU 全 7 任务 checkpoint（仅见 LVU `genre` 1 个任务的 best/latest） | 仅 `genre` 任务存在；其余任务未见 checkpoint |
| TensorBoard `events.out.tfevents*` / W&B 记录 | 未找到 |
| 独立 `.log` 之外的 profiling 输出 | 仅有 `train.py --profile` 的可选 PyTorch Profiler 代码；未找到 `./logs/profiler` 产物 |
| Table 2–5 基线适配代码（SeerAttention / MMInference / Performer / Longformer） | 未找到 |
| Table 6–8 的 gating 权重统计与分类脚本 | 未找到 |
| LongVideoBench / EPIC-Kitchens-100 材料 | 未找到 |
| 原始视频、抽帧、preprocessed 缓存 | 未找到（远端代码目录无 `data/*/frames`、`data/*/videos` 与 `preprocessed`） |
| 原环境 `test1` 的 pip freeze | 未找到；环境本身已删除 |
| 原始 `/mnt/SSD_4TB/zechuan/MA_LLM/MA-LMM` | 已不存在 |

原始 checkpoint 所在绝对路径、大小与 SHA256 见 `inventory/checkpoints.csv`。
