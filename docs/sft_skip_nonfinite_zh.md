# SFT v2 / v3：跳过非有限梯度窗口的独立训练配置

这组新文件从已经完成的 SFT1 export 开始，运行 SFT2，再由 Slurm `afterok` 依赖启动 SFT3。所有新 config、脚本、输出目录都带 `skip_nonfinite`，原有文件不变。

## 开关与兼容性

在 v2 / v3 的 **SFT2** config 中加入：

```json
"skip_nonfinite_gradients": true
```

字段缺省或设为 `false` 时，保留原来的数值异常处理方式；旧 config 不需要添加这个字段即可训练或续训。开关不改变模型结构、数据格式或 SFT1 export 的选择。已有有效的 SFT2 checkpoint 可以按原 `resume` 用法恢复，并选择是否启用这个开关；是否能加载仍取决于原来的模型、采样及 checkpoint 兼容检查。

启用后，任意 rank 在更新前检测到非有限梯度，整个跨卡累积窗口被标为失效；标记持续到正常累积边界，该窗口不更新参数、Adam 状态或学习率。后续窗口重新开始，样本不会被加入永久黑名单。它不消除梯度爆炸，也不允许在权重或 optimizer 状态已经损坏时继续训练。

可恢复范围是反向传播的原始梯度、累积梯度和更新前的梯度分片。输入、前向输出、参数或 Adam 状态出现非有限值仍会同步中止；本功能不承诺消除所有数值错误。坏窗口内仍执行剩余 microbatch，使所有 rank 按原顺序完成通信，在正常累积边界统一跳过。

`global_steps`、`max_steps`、保存间隔及 checkpoint 中原有的 `optimizer_steps` 字段继续按**已消耗的累积窗口**计数，保留旧训练/续训语义。启用功能后的 `metrics.jsonl` 另有 `optimizer_step_skipped`、`skipped_windows`、`successful_optimizer_steps` 和 `skipped_window_rate`；每次跳过都写入一条记录。实际成功更新次数为 `global_steps - skipped_windows`，学习率只随成功更新推进，因此大量跳过会减少实际训练量，也会使学习率进度落后于数据进度。原生 checkpoint 保存跳过计数，恢复后继续累计。

`numerics/` 保存各 rank 的异常位置、样本记录和 `skip_window` 事件；重复异常各自留档。单次被跳过的样本在后续 epoch 再次采到时会重新计算，只要其所在窗口全部正常，就可以参与更新。

**SFT3 文件名中的 `skip_nonfinite` 表示它读取对应的新 SFT2 export；SFT3 本身没有新增这个开关。** 不要向 SFT3 config 添加 `skip_nonfinite_gradients`。

## 六条训练链

下表中的路径均相对 ILVR 仓库根目录。每行的 SFT3 `stage2_path` 都是该行 SFT2 输出目录加 `/export`。所有新配置初始为 `resume: null`，从各自已完成的 SFT1 export 开始新训 SFT2。

| 版本 / 路线 | 已完成的 SFT1 export | SFT2 输出目录 | SFT3 输出目录 |
|---|---|---|---|
| v2 原始版 | `outputs/sft1_v2/export` | `outputs/sft2_v2_skip_nonfinite` | `outputs/sft3_v2_skip_nonfinite` |
| v2 fix，已重训 SFT1 | `outputs/sft1_v2_detach/export` | `outputs/sft2_v2_detach_skip_nonfinite` | `outputs/sft3_v2_detach_skip_nonfinite` |
| v2 fix，复用原始 SFT1 | `outputs/sft1_v2/export` | `outputs/sft2_v2_detach_reuse_sft1_skip_nonfinite` | `outputs/sft3_v2_detach_reuse_sft1_skip_nonfinite` |
| v3 原始版 | `outputs/sft1_v3/export` | `outputs/sft2_v3_skip_nonfinite` | `outputs/sft3_v3_skip_nonfinite` |
| v3 fix，已重训 SFT1 | `outputs/sft1_v3_detach/export` | `outputs/sft2_v3_detach_skip_nonfinite` | `outputs/sft3_v3_detach_skip_nonfinite` |
| v3 fix，复用原始 SFT1 | `outputs/sft1_v3/export` | `outputs/sft2_v3_detach_reuse_sft1_skip_nonfinite` | `outputs/sft3_v3_detach_reuse_sft1_skip_nonfinite` |

两代版本分别使用 `configs/sft_v2/`、`configs/sft_v3/` 下的文件；对应 Slurm 脚本分别在 `scripts/v2/`、`scripts/v3/`，文件名相同但没有 `.json` 后缀：

| 路线 | SFT2 配置文件 | SFT3 配置文件 |
|---|---|---|
| 原始版 | `sft2_skip_nonfinite.json` | `sft3_skip_nonfinite.json` |
| fix，已重训 SFT1 | `fix/sft2_retrained_sft1_skip_nonfinite.json` | `fix/sft3_retrained_sft1_skip_nonfinite.json` |
| fix，复用原始 SFT1 | `fix/sft2_reuse_sft1_skip_nonfinite.json` | `fix/sft3_reuse_sft1_skip_nonfinite.json` |

`retrained_sft1` 指使用已经重训完成的 SFT1，不会重新提交 SFT1。原始版保留 `detach_history: false`，两种 fix 都保留 `detach_history: true`。

其他训练参数逐项继承对应的现有配置。特别是：两代 fix 的已重训 SFT1 路线保留 SFT2 `gradient_accumulation_steps: 4`；原始版和复用路线为 `16`。SFT3 的复用路线保留 `collapse_weight: 0.2`，原始版和已重训路线为 `0`。本次不统一这些已有差异。

## 从 SFT2 连续提交 SFT2 → SFT3

在训练服务器 ILVR 根目录选择所需的一条命令。每条仅提交两项任务；SFT2 成功后才运行对应 SFT3，不提交 SFT1。

```bash
# v2 原始版
bash scripts/v2/launch_from_sft2_skip_nonfinite.sh
# v2 fix：使用已重训的 SFT1
bash scripts/v2/fix/launch_from_sft2_skip_nonfinite.sh retrained-sft1
# v2 fix：复用原始 SFT1
bash scripts/v2/fix/launch_from_sft2_skip_nonfinite.sh reuse-sft1

# v3 原始版
bash scripts/v3/launch_from_sft2_skip_nonfinite.sh
# v3 fix：使用已重训的 SFT1
bash scripts/v3/fix/launch_from_sft2_skip_nonfinite.sh retrained-sft1
# v3 fix：复用原始 SFT1
bash scripts/v3/fix/launch_from_sft2_skip_nonfinite.sh reuse-sft1
```

fix 的连续提交脚本要求明确指定 `retrained-sft1` 或 `reuse-sft1`，不隐式选择。所有脚本保留对应旧脚本的分区、GPU 数、CPU 数、conda 环境、训练目录及 Hugging Face 镜像设置；新作业名和日志名也带 `skip_nonfinite`。

也可以单独提交某阶段，例如：

```bash
sbatch scripts/v2/fix/sft2_retrained_sft1_skip_nonfinite
# 等该路线 SFT2 成功导出后，再单独提交 SFT3：
sbatch scripts/v2/fix/sft3_retrained_sft1_skip_nonfinite
```

## 续训

新路线中断后，在该路线的新 SFT2 配置中将 `resume` 设置为它自身的 `checkpoints/` 或具体完整 checkpoint 目录，保留该路线的 `output_dir` 和 `warmup_path`，然后重新提交对应 SFT2 脚本。旧路线也可继续使用原配置、原输出目录续训；新开关缺省为关闭。若要在旧路线续训时打开功能，可复制旧配置后只增加开关并按原 checkpoint 续训，避免同时变更无关训练参数。

本组启动脚本负责提交任务；现有 SFT1 export 和训练数据必须在配置所指的服务器路径上可访问。

## 验证

本地新增的 14 项 CPU 测试已通过，包含真实双进程 Gloo 同步、v2/v3 实际训练循环、旧格式 checkpoint 恢复、开关前后相同的续训签名，以及开启后 DeepSpeed 配置不变。测试覆盖 Inf/NaN 出现在首个、中间、最后一个 microbatch 和 GAS=1；跳过时参数、Adam 和学习率不变，下一正常窗口与未经历坏窗口的基线完全一致。训练循环使用小模型、真实 AdamW 与显式模拟的 ZeRO 生命周期，不能替代 GPU 原生验证。

```bash
python -m unittest tests.test_sft2_nonfinite_skip tests.test_sft2_nonfinite_compatibility tests.test_sft2_nonfinite_training -v
```

已有 v2/v3 的训练循环、启动、采样、流水线及 SFT2→SFT3 导出衔接回归通过。Windows 本地回归使用 UTF-8 和仓库内的定制 Transformers。共享 offload 旧测试中的 `test_separate_defaults_keep_existing_prepared_and_teacher_paths` 仍有一个与本次无关的配置断言：测试要求默认 `resume` 为 `null`，仓库已有 `configs/sft2_offload/latent.json` 却配置了具体 checkpoint；本次保留原文件，未改动这一默认值。

另有原生双卡验收脚本，使用实际 DeepSpeed 0.18.0、ZeRO-2、CPUAdam 和 NCCL，覆盖原始/fix 两种历史策略、跳过后的 checkpoint 恢复及跨 rank 权重一致性。在具备至少两张 GPU 的训练服务器环境运行：

```bash
# BF16 完整矩阵：v2/v3 × 原始/fix × GAS=4/GAS=1
python -m tests.test_sft2_nonfinite_deepspeed --bf16
# 与现有原始/复用配置相同的 GAS=16
python -m tests.test_sft2_nonfinite_deepspeed --bf16 --gas 16
```

当前本机没有 CUDA 和 DeepSpeed，原生验收仅确认能报告 `status: skipped`，尚未在 GPU 上实跑，也未提交服务器训练任务。依赖缺失时的 skipped 不等于验证通过。
