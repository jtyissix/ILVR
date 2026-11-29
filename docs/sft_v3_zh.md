# SFT v3：选定 decoder 层的 KV-cache interaction

## Detach 训练入口

SFT1、SFT2 都支持 JSON 布尔字段 `detach_history`，默认 `false`，保持原来的完整回传。设置为 `true` 时，只截断 interaction 读取的选定层历史 K/V，不改变前向数值、不冻结 backbone，也不截断 decoder 自身缓存或 SFT2 action/visual latent 递推。Interaction 参数及 SFT1 adapter 仍正常训练。SFT3 已移除 interaction，配置不包含这个字段；它继续训练相应 SFT2 的导出。

在服务器 ILVR 根目录执行以下二选一入口：

```bash
# 从原始 backbone 开始：detach SFT1 -> detach SFT2 -> SFT3
bash scripts/v3/fix/launch.sh

# 复用已训练的非 detach SFT1：detach SFT2 -> SFT3
bash scripts/v3/fix/launch_from_sft2.sh
```

两套入口采用原有 sbatch/conda/资源框架和 `afterok` 依赖。新脚本的作业名、stdout/stderr 文件名区分版本及方案。所有配置位于 `configs/sft_v3/fix/`，SFT1/SFT2 的 `detach_history` 已设为 `true`，`resume` 均为 `null`。原入口和原输出目录不被这两套方案覆盖。

| 方案 | 配置文件 | 输出目录 |
| --- | --- | --- |
| 从头 SFT1 | `sft1.json` | `outputs/sft1_v3_detach` |
| 从头 SFT2 | `sft2.json` | `outputs/sft2_v3_detach` |
| 从头 SFT3 | `sft3.json` | `outputs/sft3_v3_detach` |
| 复用 SFT1 后的 SFT2 | `sft2_reuse_sft1.json` | `outputs/sft2_v3_detach_reuse_sft1` |
| 复用方案的 SFT3 | `sft3_reuse_sft1.json` | `outputs/sft3_v3_detach_reuse_sft1` |

完整链的 SFT2 从新 `outputs/sft1_v3_detach/export` 初始化；复用链的 `warmup_path` 保留创建 fix 配置时原 `configs/sft_v3/sft2.json` 的路径，当前为 `outputs/sft1_v3/export`。如服务器旧模型实际位置有变化，修改 `sft2_reuse_sft1.json` 的 `warmup_path`。各方案 SFT3 均指向自己对应的 SFT2 `output_dir/export`。

Prepared 数据、subtask 采样和 teacher 缓存沿用原配置：有 teacher 缓存时继续复用，不会因为打开 detach 重建；从头训练这里指重训 SFT1/SFT2/SFT3，不指重做数据或 teacher。旧非 detach SFT1 export 可直接作为 detach SFT2 的初始化，模型结构和权重 shape 不变。

`train_config.json`、`run_info.json` 和组件导出记录 `detach_history`。优化器续训签名包含打开 detach 后的训练语义，因此不能把非 detach 优化器 checkpoint 当作 detach 的精确续训；关闭 detach 时仍兼容原来没有这个字段的签名。使用现有 SFT1 export 开始新的 SFT2 训练不受此限制。

## 一键运行

在服务器 ILVR 根目录执行：

```bash
bash scripts/v3/launch.sh
```

脚本按 `SFT1 → afterok → SFT2 → afterok → SFT3` 提交三个单机、四 GPU 作业；CPU 数为 20/64/20，分区为 `a01,h01`，排除 `g55,g89`，沿用 v2 设置。资源调整在三个 sbatch 文件的 `#SBATCH` 中完成。各作业只执行一次 Python 入口，由入口启动 torchrun，勿额外套一层 torchrun。

三个 sbatch 文件以 v2 为基础，只替换最后的 Python 训练命令。作业名仍为 `sft1`、`sft2`、`sft3`；stdout/stderr 路径与文件名完全沿用 v2：`/home/fit/renjujty/WORK/log/stdout.%j.sft1`、`stderr.%j.sft1`，另两阶段对应 `sft2`、`sft3`。环境仍通过 `source /home/fit/renjujty/WORK/anaconda3/bin/activate` 和 `conda activate ilvr` 激活，工作目录仍为 `/home/fit/renjujty/jty/ilvr-train/ILVR/`。

launch.sh 沿用 v2 的三次 `sbatch --parsable` 和 `afterok` 链路，仅增加切换到脚本所在目录，便于从项目根目录调用。提交端不激活 conda、不运行 Python、不重定向日志，不使用额外 common.sh 或环境变量覆盖层。该入口不接收参数；旧版新增的 `--dry-run` 已移除，传入时直接报错退出，不会提交作业。前置作业失败时后续依赖不会执行，提交命令失败时按 v2 的 `set -e` 退出。

每个作业运行 `sft_v3.pipeline`，产生独立 run ID。训练及导出成功后，必须有本次运行的 `completion.json`，且 `finished_all_epochs=true`、epoch 数正确、导出文件存在，才返回成功放行下一阶段。旧完成标记不能放行新作业。依赖链要求 `mode=train`、`max_steps=null`；smoke 或部分训练使用下面的独立入口。

## 代码、配置和产物

模型、训练及导出位于 `sft_v3/sft1`、`sft_v3/sft2`；公共 KV attention 和启动逻辑位于 `sft_v3`。配置为 `configs/sft_v3/{sft1,sft2,sft3}.json`。SFT3 的轻量入口为 `sft_v3.stage3`，训练适配为 `sft_v3.stage3_train`，复用原 SFT3 模型、loss、collator、优化器工具和导出逻辑。

| 阶段 | 输入 | 输出 | 优化器策略 |
| --- | --- | --- | --- |
| SFT1 | 配置的 Qwen backbone；`data/sft1/prepared` | `outputs/sft1_v3/export` | ZeRO-2，GPU AdamW |
| SFT2 | `outputs/sft1_v3/export`；`data/sft2/prepared`；已有 teacher | `outputs/sft2_v3/export` | ZeRO-2，CPUAdam optimizer offload |
| SFT3 | `outputs/sft2_v3/export`；复用 SFT2 prepared | `outputs/sft3_v3/export` | 原 SFT3 ZeRO-2 |

默认 epochs 为 3/2/2，micro batch 均为 1，梯度累积为 8/16/16。`gpu_ids`、`num_gpus` 为 null，使用 Slurm 分配后的可见 GPU。数据路径、训练超参数和 subtask 频率从当前 v2 JSON 继承；输出、配置及版本身份独立。原 v2 模型和脚本未改动。

独立运行：

```bash
python -m sft_v3.sft1.run --config configs/sft_v3/sft1.json
python -m sft_v3.sft2.run --config configs/sft_v3/sft2.json
python -m sft_v3.stage3 --config configs/sft_v3/sft3.json
```

## KV attention 的精确定义

两阶段的 `kv_cache_layer` 默认是 **21**，使用 **1-based** 编号，因此读取 `cache[20]`。两阶段必须使用相同层号以转移 interaction 参数；越界在加载模型配置时拒绝。

SFT1 用原有 helper adapter 的 16 个槽构造 query；SFT2 用当前 helper 的 4×4 pooled 特征构造 query。query 经可训练投影得到 backbone query-head 布局，并按每个 interaction token 的实际三轴 position_ids 应用 mRoPE。选定层缓存中的 **post-mRoPE K** 和 **原始 V** 直接进入 cross attention，不重新投影 K/V，不给 K 重复施加 RoPE。输出投影回 fusion_dim，接上原 helper latent attention、FFN 和输出投影。

KV attention 的 head 数和 head_dim 来自 backbone，保留 GQA；`fusion_heads` 仍控制 helper attention/adapter。当前 interaction 起点为 b 时，只读取同一条样本 `position < b` 的有效前缀；全部 query 共用这段前缀，不使用会错误截断历史的三角 cross-attention mask。padding、其他样本、当前 interaction 及未来内容均不可见。

缓存来自原 `DecoderExecutor` 的训练前向。K/V 不 detach，梯度能回到选定层的 k_proj/v_proj、前面的 decoder 层及历史 interaction。SFT1 仍为文本 CE；SFT2 的 CE、visual、action words、action state loss 及其归一化方式保持原样。SFT3 继续用上一 hidden state 自回归产生 action/interaction/visual latent，默认 `collapse_targets="0"`。

## 性能与缓存复用

默认增量模式不增加 backbone 前向，不另建 hidden-state 历史供 interaction 读取。activation checkpointing 开启时，选取样本、拼接历史 KV 和 cross attention 都在重算块内部执行；checkpoint 保存不可变 KV chunks，不为每个 interaction 保存完整拼接前缀。FlashAttention 路径直接使用 GQA KV heads；SDPA 为数值测试和非 FlashAttention 配置提供等价路径。

正常训练不自动 prepare：复用原 `records.jsonl`、manifest、record_id、图像处理结果及边界布局。`subtask_index=null` 仍指向各 prepared 目录中的 **subtasks_v2.json**，不因版本升级换名重建。已有索引直接复用；仅缺失索引时一次性读取原始标签建立索引，不打开图片或重新分词。

保留 `subtask_frequencies: {source: {subtask: frequency}}`。0 停用，0.5 每轮随机抽一半，2 完整重复两遍；未指定项为 1。各 subtask 独立计算样本数，不归一化为总占比，不改变 loss 权重。原长度分桶、分布式切分、零 loss dummy、随机种子和精确续训逻辑保持一致。默认 `zebra_cot_subset.visual_search=0.25`，其余现有类别为 1。

```bash
python -m sft_v3.sft1.run --sampling-report
python -m sft_v3.sft2.run --sampling-report
```

修改频率无需重建 prepared、subtask 索引或 teacher。每轮输出 `sampling_epoch_NNN.json`。主动修改字段映射时才使用 `--build-index`；首次新增数据时才显式使用 `--prepare`。

`teacher_cache_dir=null` 优先复用 `prepared_dir/teacher`；其无 manifest 而 `teacher_v2` 有 manifest 时复用后者。兼容旧 `action_states`、v2 `targets` 和 v3 `targets`，不迁移或改写旧缓存。已有缓存作为固定监督，不因新 SFT1 export、layer 或采样配方变化而重算，不要求 teacher 和 student 结构相同。

只有 teacher 缓存没有 manifest 时，SFT2 入口才自动加载当前 SFT1 v3 teacher 生成 targets，然后开始训练；原子写入的已完成 target 可在中断后复用。要主动更换 teacher，配置新的空目录。旧 targets 不代表当前 v3 teacher 重算的输出。

## 启动与恢复

三阶段正常启动都不遍历图片、不校验 records 内容哈希、不扫描所有 teacher targets、不计算权重内容哈希、不运行旧 preflight。只检查必要的配置、manifest 结构和导出身份；必要的 shape、边界和文件可读性在实际 batch 使用时处理。读 records、加载模型、分布式初始化仍需要正常耗时。

SFT1/SFT2 使用 v3 checkpoint 格式和训练签名，签名包含 kv_cache_layer、采样配方和模型语义；不能把 v2 optimizer checkpoint 当作 v3 精确续训。调整层号或频率使用新运行。输出已有 checkpoint 时需设置 `resume` 或新 output_dir；launch 不自动覆盖或猜测恢复点。SFT1 导出记录完整 KV 架构，SFT2 严格检查后转移。SFT2 导出仍保留原 SFT3 所需的 backbone 和 latent boundary 格式，另记录 v3 training_format 和 export_id。

## 验证

```bash
PYTHONPATH=transformers/src:. python -m pytest tests/test_sft_v3_*.py tests/test_sft_v2_*.py -q
```

测试覆盖真实小型 Qwen 的前向/梯度与三阶段导出、GQA/mRoPE、KV 层选择、padding 和因果隔离、增量与重算一致性、checkpoint 存储、旧缓存复用、无扫描启动、CPU offload 训练入口，以及通过 mock sbatch 执行真实 Bash 脚本的成功和失败分支。Windows 运行 shell 测试需设置 `ILVR_TEST_BASH` 指向 Git Bash；Python 设置 `PYTHONUTF8=1`。CUDA FlashAttention 内核与真实 DeepSpeed/Slurm 训练需在服务器环境验证，本地 CPU 测试不等同于集群实跑。
