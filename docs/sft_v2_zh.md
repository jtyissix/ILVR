# SFT v2：完整历史 interaction 与 subtask 配比

## Detach 训练入口

SFT1、SFT2 都支持 JSON 布尔字段 `detach_history`，默认 `false`，保持原来的完整回传。设置为 `true` 时，只截断 interaction 读取的全部历史的最终层 hidden states，不改变前向数值、不冻结 backbone，也不截断 decoder 自身缓存或 SFT2 action/visual latent 递推。Interaction 参数及 SFT1 adapter 仍正常训练。SFT3 已移除 interaction，配置不包含这个字段；它继续训练相应 SFT2 的导出。

在服务器 ILVR 根目录执行以下二选一入口：

```bash
# 从原始 backbone 开始：detach SFT1 -> detach SFT2 -> SFT3
bash scripts/v2/fix/launch.sh

# 复用已训练的非 detach SFT1：detach SFT2 -> SFT3
bash scripts/v2/fix/launch_from_sft2.sh
```

两套入口采用原有 sbatch/conda/资源框架和 `afterok` 依赖。新脚本的作业名、stdout/stderr 文件名区分版本及方案。所有配置位于 `configs/sft_v2/fix/`，SFT1/SFT2 的 `detach_history` 已设为 `true`，`resume` 均为 `null`。原入口和原输出目录不被这两套方案覆盖。

| 方案 | 配置文件 | 输出目录 |
| --- | --- | --- |
| 从头 SFT1 | `sft1.json` | `outputs/sft1_v2_detach` |
| 从头 SFT2 | `sft2.json` | `outputs/sft2_v2_detach` |
| 从头 SFT3 | `sft3.json` | `outputs/sft3_v2_detach` |
| 复用 SFT1 后的 SFT2 | `sft2_reuse_sft1.json` | `outputs/sft2_v2_detach_reuse_sft1` |
| 复用方案的 SFT3 | `sft3_reuse_sft1.json` | `outputs/sft3_v2_detach_reuse_sft1` |

完整链的 SFT2 从新 `outputs/sft1_v2_detach/export` 初始化；复用链的 `warmup_path` 保留创建 fix 配置时原 `configs/sft_v2/sft2.json` 的路径，当前为 `outputs/sft1_v2/export`。如服务器旧模型实际位置有变化，修改 `sft2_reuse_sft1.json` 的 `warmup_path`。各方案 SFT3 均指向自己对应的 SFT2 `output_dir/export`。

Prepared 数据、subtask 采样和 teacher 缓存沿用原配置：有 teacher 缓存时继续复用，不会因为打开 detach 重建；从头训练这里指重训 SFT1/SFT2/SFT3，不指重做数据或 teacher。旧非 detach SFT1 export 可直接作为 detach SFT2 的初始化，模型结构和权重 shape 不变。

`train_config.json`、`run_info.json` 和组件导出记录 `detach_history`。优化器续训签名包含打开 detach 后的训练语义，因此不能把非 detach 优化器 checkpoint 当作 detach 的精确续训；关闭 detach 时仍兼容原来没有这个字段的签名。使用现有 SFT1 export 开始新的 SFT2 训练不受此限制。

新代码位于 `sft_v2/sft1`、`sft_v2/sft2`，配置为 `configs/sft_v2/sft1.json`、`configs/sft_v2/sft2.json`。下面的命令均在 ILVR 根目录执行，沿用原训练环境及 vendored Transformers。

## SFT2 按 loss 定位异常梯度

合并后的 `raw_gradient` 无法区分异常源自文本 CE、visual、action words 还是 action state。
可在同一次前向图、同一组权重上分别检查四项 loss（以及组合 loss）对各个 action/visual
latent 输入的梯度。默认关闭；下面只在第 12 次更新、第 3 个 microbatch 开启：

```bash
sbatch --export=ALL,ILVR_LOSS_PROBE_UPDATE=12,ILVR_LOSS_PROBE_MICROBATCH=2 scripts/v2/fix/sft2_reuse_sft1
```

在已分配 GPU 的交互环境也可以运行：

```bash
ILVR_LOSS_PROBE_UPDATE=12 ILVR_LOSS_PROBE_MICROBATCH=2 \
python -m sft_v2.sft2.run --config configs/sft_v2/fix/sft2_reuse_sft1.json
```

代码需先同步到服务器。`update` 从 1 开始，`microbatch` 从 0 开始且小于梯度累积步数；
环境变量应传给全部 ranks。保持原来的权重来源、数据、seed、GPU 数量与训练配置，
并核对报告中的 `record_ids`，才能对应原故障样本。若没有第 11 步的完整 checkpoint，
需要从原初始化重跑前 11 次更新；仅用 SFT1 权重测试该样本不等价于故障时的状态。

输出位于原输出目录的 `numerics/loss-probe-*-update-00000012-micro-002-rank-*.json`，
逐 loss 完成记录也会写入原来的 `rank-*.jsonl`，stdout 中搜索 `loss_probe_summary` 可得到
每卡每项 loss 的简短摘要。报告含样本 ID、各项 loss 的权重与全局
分母、`nonfinite_nodes`、`largest_finite_nodes`，以及每个 latent 节点的梯度最大绝对值和
FP64 L2 范数。节点的 row/segment/step 均从 0 开始。比如 `objectives.visual` 下的
action 节点异常，说明 visual loss 的梯度传到了 action 节点，不能据此归咎于 action loss。
四项都有限但 combined 异常时，应检查组合后的梯度叠加。

这是对非叶子激活的 VJP 诊断，不是各 loss 的完整参数梯度扫描；所有被观测节点有限也
不能排除 decoder 内部或参数梯度处溢出。诊断保留计算图，不调用 optimizer step、不
写参数 `.grad`，随后仍执行原来的完整 backward 和数值保护。只在目标 microbatch 增加
最多五次反向遍历；不改变 loss、detach 规则或 checkpoint 签名。CPU 小模型已验证开启/
关闭 activation checkpointing 时参数 hook 不触发、最终训练梯度不变；实际 CUDA、
FlashAttention 和 DeepSpeed 环境仍需服务器验证。

## 模型变化

当前 interaction 块从位置 b 开始时，其历史分支读取该样本所有 `position < b` 且 `attention_mask=true` 的 decoder hidden states。包括题目、题图、历史 CoT、结构 token、之前的 interaction，以及各阶段实际存在的 helper 图像状态或 action/visual latent。保留梯度，不截断、不压缩；不包含当前 interaction 块自身和未来内容。

原始题图的独立 image attention、打分和 gate 参数已删除。题图仍进入 backbone，并通过历史状态提供信息。当前 helper 的 query 路径保留：SFT1 使用原 adapter 的 16 个槽，SFT2 使用 4×4 pooled helper 特征。两阶段 loss 定义不变。

历史来自实际 decoder chunks，不增加 backbone 前向。完整历史 attention 的时间和显存仍会比局部 memory 增加。正常训练不保存用于调试的完整历史副本；需要检查时调用 `trajectory(..., capture_history=True)`。

## 使用已有 prepared 启动

先检查配置中的服务器路径：SFT1 的 `model_path`、两阶段的 `prepared_dir`，以及 SFT2 的 `warmup_path`。默认 prepared 路径与旧版本相同，输出使用新的 `outputs/sft1_v2`、`outputs/sft2_v2`，`resume` 默认 null。

```bash
python -m sft_v2.sft1.run
```

SFT1 v2 完成后，直接启动 SFT2。已有 teacher 缓存直接复用；没有缓存时，入口会先生成，再自动开始训练：

```bash
python -m sft_v2.sft2.run
```

所有命令均支持 `--config /path/to/config.json`。GPU 选择仍使用配置中的 `gpu_ids` 和 `num_gpus`。缺缓存时，teacher 使用所选 GPU 并行生成，每个 GPU 一份冻结 teacher；中断后重跑同一启动命令会复用已原子写入的 targets。`--prepare-teacher` 仅用于希望处理缓存后退出、不开始训练的情况，正常启动无需这个参数。

正常训练启动不会扫描原始 JSON、逐张 stat 图片、计算 records/图片/teacher 张量哈希，也不会自动运行数据 prepare。有 teacher 缓存时只读取其 manifest 格式和 identity，不比较旧 teacher 权重、源码、图片或当前 SFT1 export_id，不遍历 target 文件、不加载 teacher 模型。实际批次读取仍保留张量形状和图片 grid 的必要检查。读入 records、加载 student 模型和分布式初始化本身仍需要时间。

`teacher_cache_dir=null` 默认优先使用原 `prepared_dir/teacher`；该目录无 manifest 而 `prepared_dir/teacher_v2` 已有 manifest 时复用后者；两者都没有时在 `prepared_dir/teacher` 生成。显式填写目录则使用指定路径，不自动改写路径。

兼容原 `sft2-action-teacher-v1` 缓存的 `action_states` 和新版缓存的 `targets`，原文件不会被迁移或改写。复用旧缓存表示继续使用旧 teacher 的固定 action-state 监督，不要求 teacher 与 student 具有相同 interaction 结构，也不把旧 targets 当成新版 teacher 重算的结果。若要主动换一套 teacher 监督，将 `teacher_cache_dir` 指向新的空目录即可；生成时会记录当前 SFT1 export_id。缺失 target 或 action 数/hidden size 不符时，在读取对应样本时报错，不在启动时全量检查。

如果确实需要第一次准备新数据，显式运行：

```bash
python -m sft_v2.sft1.run --prepare
python -m sft_v2.sft2.run --prepare
```

该操作沿用原 prepare 流程并写入配置指定的 prepared 目录；已有 prepared 无须运行。`mode=prepare_only` 也表示显式准备。

## 每个 subtask 的 epoch 频率

两阶段分别设置以下字段：

| 字段 | 含义 |
| --- | --- |
| `subtask_frequencies` | 唯一配比参数：`source -> {subtask: frequency}` |
| `subtask_fields` | `source -> 原始数据字段路径`，仅构建索引时使用 |
| `subtask_index` | 独立索引路径；null 表示 `prepared_dir/subtasks_v2.json` |

未填写的 subtask 默认频率为 1，空表 `{}` 表示全部样本每轮恰好出现一次。0 停用；0.5 每轮随机抽取一半，不放回；2.3 表示完整两遍，再随机抽取约 30%。各 subtask 独立计算，不做 source 或全局归一化，也不设置整轮目标数量。未知 source/subtask 名会报错。

例如下面只演示语法，`task_a`、`task_b` 必须替换为实际标签；数字不是推荐配方：

```json
{
  "subtask_frequencies": {"comt": {"task_a": 0.5, "task_b": 2.3}},
  "subtask_fields": {"comt": "metadata.subtask"},
  "subtask_index": null
}
```

此例只调整 comt 的两个 subtask，其余数据保持一次。每组实际数量为 `floor(原数量 × frequency + 0.5)`；整轮长度是各组数量之和，小数据组可能有取整偏差。频率按样本数计算，不代表 token 数或 loss 权重；loss 仍使用原来的各项分母归一化。

现有 prepared 通常只保存 source/source_line，没有统一的 subtask。SFT1、SFT2 的 `run` 入口会在索引缺失且已配置 `subtask_fields` 时自动建立一次，然后继续训练；已有索引直接复用。构建发生在 launcher 中、torchrun 启动前，不会每个 rank 重复执行。正常启动不需要额外命令。

两份默认 JSON 已按现有改写流程补全 12 类，频率均为 1，字段映射也已配置：

| source | subtask | 标签来源 |
| --- | --- | --- |
| `comt` | `creation`、`deletion`、`selection`、`update` | 原 `type`；缺失/default 时按原改写脚本从 `image_input` 路径取类别 |
| `refocus` | `chartqa_h_bar`、`chartqa_v_bar` | 保留下来的 `source` |
| `visual_cot` | `gqa` | `preprocess.source_file` 中的 `gqa_cot_train.jsonl`（兼容有/无父目录） |
| `zebra_cot_subset` | `visual_search`、`geometry`、`3d_counting`、`physics`、`chemistry` | `preprocess.subset` |

核对依据为原改写脚本、本地 ReFocus 全量元数据统计和云端数据卡：[CoMT 四类与图像目录](https://huggingface.co/datasets/shuai22/comt/commit/43113c3a6258ae6323e1b89f131a98a02d809935)、[ReFocus train 的 source 字段](https://huggingface.co/datasets/ReFocus/ReFocus_Data)、[Visual-CoT detailed 文件列表](https://huggingface.co/datasets/deepcs233/Visual-CoT/tree/main/cot_with_detailed_reasoning_steps)、[Zebra 子集清单](https://huggingface.co/datasets/multimodal-reasoning-lab/Zebra-CoT)。ReFocus 的 tablevqa 为缺少训练 thoughts 的测试部分；Visual-CoT 改写脚本只读 detailed GQA train；Zebra 只处理脚本 SUBSETS 指定的五类。因此未把完整上游数据集的其他子集加入训练配方。这里确认的是现有处理流程的类别集合，服务器 hard 筛选、prepare 后各类实际数量以一次性索引结果为准。

若主动更换字段映射或 prepared，需要重建已有索引时，才单独运行 `python -m sft_v2.sft1.run --build-index` 或 `python -m sft_v2.sft2.run --build-index`。`--sampling-report` 也会自动补建缺失索引。

它按 source/source_line 读取原始标签，写独立索引；不打开图片、不重新分词、不改 records 或 record_id。优先复用 prepared 已有的 subtask；无法从映射字段及上述来源规则识别时记为 `__unknown__`，命令输出各组计数。索引完成后训练无需原始 JSON。修改频率不必重建索引或 teacher；更换字段映射或 prepared 时需显式重建。`subtask_fields` 与 `subtask_index` 仅用于识别标签，不参与配比计算。

无需 GPU 即可查看实际整轮配额：

```bash
python -m sft_v2.sft1.run --sampling-report
python -m sft_v2.sft2.run --sampling-report
```

组内每遍都随机打乱；完整遍历后再打乱重复，最后一遍取需要的随机子集。随机种子由 seed 和 epoch 决定，支持精确恢复。全局抽样后按原长度分桶方式构造窗口，再切给各 rank；最后一个窗口用原有零 loss dummy 补齐。

每轮输出 `sampling_epoch_NNN.json`，包含整轮 epoch_samples，以及各组 available、frequency、sampled、effective_frequency。报告描述完整 epoch 的计划；若 max_steps 提前停止，已消费部分的频率可能不同。

## 断点和第三阶段

新版训练 checkpoint 与旧版隔离；旧 optimizer checkpoint 不直接 resume。新版 signature 包含 subtask 频率、索引内容、模型语义和 world size，保证恢复后的顺序一致。调整频率应使用新的训练运行，不能冒充原断点的精确续训。

SFT2 v2 的导出继续保留原有 backbone/latent boundary 接口，`stage2_recipe.json` 的 `format` 保留兼容的序列格式，新增 `training_format=sft2-full-history-v2` 和 `history_policy`；interaction 自身使用新的格式标记。现有 SFT3 可直接将 `stage2_path` 指向 `outputs/sft2_v2/export`，无需修改 SFT3。

已提供 `configs/sft_v2/sft3.json`，执行 `python run_sft3.py --config configs/sft_v2/sft3.json`。它调用原 SFT3 代码：action、interaction、visual latent 均使用上一 hidden state 自回归产生，保留自由探索逻辑，不加载 interaction module、helper 或 auxiliary decoder。默认 `collapse_targets="0"`，仅文本 CE。SFT3 原启动校验和采样逻辑也保持原样，新增频率参数仅作用于前两阶段。

## DeepSpeed 与 sbatch 依赖路径

SFT1 使用 `configs/sft_v2/zero2.json`：ZeRO-2，optimizer 留在 GPU。SFT2 使用 `configs/sft_v2/zero2_offload.json`：ZeRO-2 + CPU optimizer offload，实际构建 DeepSpeedCPUAdam，复用原 offload 的固定梯度归约顺序和数值保护；模型参数仍在 GPU。SFT3 保持 `configs/sft3/zero2.json`。

下表路径均相对 ILVR 根目录，无时间戳后缀。每个 sbatch 脚本先切换到该目录并激活训练环境，使用 `set -euo pipefail` 保证失败传播。

| 作业 | 配置 / 命令 | 输入 | 固定产物 |
| --- | --- | --- | --- |
| SFT1 | `python -m sft_v2.sft1.run --config configs/sft_v2/sft1.json` | `model_path`、`data/sft1/prepared` | `outputs/sft1_v2/export` |
| SFT2（自动处理 teacher） | `python -m sft_v2.sft2.run --config configs/sft_v2/sft2.json` | `warmup_path=outputs/sft1_v2/export`、`data/sft2/prepared`、已有 `teacher` 缓存 | `outputs/sft2_v2/export`；缺缓存时才生成 teacher |
| SFT3 | `python run_sft3.py --config configs/sft_v2/sft3.json` | `stage2_path=outputs/sft2_v2/export`、`data/sft2/prepared` | `outputs/sft3_v2/export` |

依赖顺序为 `SFT1 → SFT2 → SFT3`，使用 `sbatch --dependency=afterok:<上一个jobid>`。无需独立 teacher 作业、额外 teacher 命令或提前运行 `--build-index`；缺失索引由各阶段启动入口自动建立，之后直接复用。

三个阶段均在各自 `output_dir` 下写 `completion.json`、`export/`、`checkpoints/global_stepXXXXXXXX/` 和 `checkpoints/latest`。当前默认 epochs 分别为 3/2/2，micro_batch_size 均为 1，gradient_accumulation_steps 为 8/8/16；`max_steps=null`、`resume=null`、`gpu_ids=null`、`num_gpus=null`。GPU 使用 Slurm 分配后可见的卡，launcher 自行启动单机 torchrun，sbatch 中每个训练作业执行一次上述命令即可。

如后续设置 `max_steps` 或 smoke，作业可能成功退出但尚未完成所有 epoch；可在脚本结尾检查 `completion.json` 的 `finished_all_epochs` 为 true，再让依赖作业启动。新版 teacher 完成标志为其 manifest 的 `complete=true`；旧版以原子发布的 manifest 为完成标志，没有 complete 字段。

## 本地验证

```bash
PYTHONPATH=transformers/src:. python -m pytest tests/test_sft_v2_*.py -q
```

测试覆盖完整历史、因果隔离、梯度与增量/重算一致性、真实小型 Qwen 和 processor、旧 prepared 的直接复用、teacher target 生成读取、SFT1 到 SFT2 转移、SFT3 加载及前后向、分布式索引切分与断点、subtask 频率、CPUAdam 构建与 offload 训练入口。无需下载权重或扫描训练集。训练入口测试替代 CUDA/DeepSpeed 运行时；完整 BF16 CUDA/DeepSpeed 训练需在服务器环境运行。
