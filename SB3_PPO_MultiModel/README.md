# RLPlace Fast 训练与回放

以下命令在 `SB3_PPO_MultiModel/` 目录执行。使用 Linux、Python 3.12 和 CPU 版 PyTorch。原生 Bifocal 和对应测试还需要 GCC。

## 选择配置

| 文件 | 用途 |
| --- | --- |
| [system1_lut32.json](configs/system1_lut32.json) | `--hardware system1_lut32`，一块 310P3 共享四个分片，MPW 共四个 PIM rank |
| [system2_lut32.json](configs/system2_lut32.json) | `--hardware system2_lut32`，与 System 1 等规格的 PyTorchSim 1N + ATLAS 4P，四个逻辑分片共享一块 NPU |
| [system2_scale.json](configs/system2_scale.json) | `--hardware system2_scale`，8N + 16P 分成 4 段，每段 2N + 4P，NPU 每块串行执行两个分片 |
| [fast_scale_288.json](configs/fast_scale_288.json) | 扩展版，Mistral Large 2 123B、Llama 3.1 405B，各 144 组，按此顺序选头 |
| [fast_qwen3_288.json](configs/fast_qwen3_288.json) | 对齐版与 System 1，Qwen3-4B、14B 各 144 组，按此顺序选头 |
| [ppo.json](configs/ppo.json) | PPO 超参数。实际步数由工况文件和命令行确定，最终参数保存在运行目录的 `ppo_config.json` |

每个模型覆盖 BS 1、4、8、16，输入和输出长度分别取 64、256、512、1024、2048、4096。调度器每批最多接纳 16 个请求，每次 forward 的 token 预算为 512，Prefill 分块为 128。热启动预热两侧权重，KV 从空开始。预热时间单列，运行期间的权重重载照常计时。

两档 System 2 沿用 System 1 单设备算力与带宽。NPU 为 70 TFLOPS、204 GB/s，PIM 为 0.6144 TFLOPS、153.6 GB/s。对齐版每块 NPU 可用 44278 MiB，每个 PIM 核可用 8 GiB。矩阵算力利用率分别为 80%、50%，启动开销分别为 1、10 μs。默认矩阵带宽利用率为 90%。两档 System 2 的 Fast 仅对 NPU 纯 Decode 的 Q、K、V、O、W1、W2、W3 和 LM head 使用 `matmul_utilization.npu.decode_projection_bandwidth=0.8`，即 163.2 GB/s。Prefill、QK、SV 和 PIM 保持原值。两套系统都用 128 GB/s、1 µs 互连。Fast 使用算子查表和 Roofline 估计时间，输出为模拟结果。

两档 System 2 的 NPU 带权投影还使用 `fast_model.npu_projection_cycles`。按 TP 逻辑分片的 K×N 区分矩阵方向。单行用 PyTorchSim 的向量归约周期，多行用小批起点和分段线性插值。405B 的 Q、W1/W3 和 W2 在 PyTorchSim 切换到普通矩阵模板时，以 `mm_from` 划分区间，新区间首个点之前取首点值。计入时间为启动一次加上算力下界、访存下界和拟合周期除以频率三者中的最大值。没有标定的形状使用原 Roofline，超过末点时周期项取末点，算力和带宽下界继续增长。QK、SV 和 PIM 矩阵保留原路径。修改标定后需重新生成受影响的固定基线与 Bifocal 输入表。

两档 System 2 的 PIM Prefill Softmax 使用 `fast_model.pim_prefill_softmax_cycles`。按 RLPlacer 的每请求、每分片分数个数乘以每个分数的向量操作数（单行 6，多行带掩码 7），查 ATLAS mpw_8ch 的 15 个原始周期点，点间线性插值。周期除以 300 MHz，再计一次启动。纯 Decode 使用原表。同批 PD 的 Prefill 全在 NPU，计时不受影响。

[Mistral Large 2 2407](https://docs.mistral.ai/models/model-cards/mistral-large-2-0-24-07) 采用 [123B 稠密结构](https://huggingface.co/second-state/Mistral-Large-Instruct-2407-GGUF/blob/main/config.json)，88 层按每段 22 层划分。405B 按 32、32、32、30 层划分，段内 NPU TP2、PIM TP4。每个 NPU 可见 128 GiB，每个 PIM 可见 64 GiB。容量仅在调度与内存管理中扩大，算子模拟器的时钟与带宽保持不变，不模拟额外访存层级。输入嵌入在首段预留容量，不计查表时间。先逐段校验容量上界，再按同编号分片的四段合计值统计占用。旧版对照中，每次 forward 按调度器选中的请求顺序均分成最多 4 个微批，层切分、TP 度数和策略动作保持固定。

## RLPlace 扩展版连续流水

扩展版以 [fast_scale_288.json](configs/fast_scale_288.json) 的 `serving.pipeline` 选择调度器。1N4P 保留单段队列，PD 与 RLPlace 一样对混合批只选批一次、提交一次。网络继续输出 Q、K、V、QK、SV、O、W1、W3、W2 九位动作，模型 ID 只用于选头。推理导出接口沿用原名。

- 正式训练使用 `mode=continuous, max_inflight=4, pd=same_batch`。按 vLLM V1 非异步 PP4 模拟运行请求优先、再接纳等待请求。最多运行 16 条请求，每次 512 tokens，Prefill 每条最多 128，KV 块长 16。每次调度直接发出全部入选行，仅占一个在途位置。没有额外单次请求上限，没有生产路径上的均分。BS16、P=8 可以一次提交全部 16 条。
- PD 与 PPO 共用调度。PD 的混合批在每个 Stage 给 Decode 分配全 PIM，给 Prefill 分配全 NPU。两者共享同一段入口，按同一批的设备时钟和端口安排，先为 Decode 的 KV 补齐排程。两侧就绪后合并本批残差，计一次跨段启动。到末段只提交一次完成事件。旧版整批串行和逐轮排空仅用于历史对照，不能传给训练或正式基线入口。
- Scheduler 区分已提交、在途和已完成 token。中间 prompt 连续提交，同段 FIFO 串行。最后一块和每次 Decode 必须等末段输出。策略以可调度请求集合判断混批，不因子批局部纯 Decode 反复切段。纯 Decode 按本段各请求第一次成功提交时的已完成历史设锚点，任意一条即将提交第 K+1 步时刷新。K 取首个候选最大 D 的 min(256,ceil(D/16))。动作在提交时绑定，奖励按连续的全局时间窗结算，末步覆盖排空。
- 每段独立检查容量，物理使用量按段开始、结束和残差传输事件更新。预排 KV 仅供同段 FIFO 使用。C9 只读取当前用量，Busy 截断到当前时刻。预检要求双侧热驻留及完整 KV 可容纳，超出范围拒绝，不拟合持续缺页。每个决策的触发原因、动作、进度和时间在 `info["segment"]`，传 `reset(options={"record": True})` 可取 `env.pipe.history`。
- 所有正式归一化时间来自 `prefill_npu_decode_pim` 的同工况整条轨迹，含填充和排空。旧版基线或旧版断点不能沿用。重新用 `dops_sb3.fixed_baselines` 生成同配置两种固定放置和新版 PD。Bifocal 的加速比与训练奖励共用同一条同批 PD 基线。逐节点 PD 只用于交叉核对加载、流量和时钟。
- vLLM v0.29.0 的 405B 层划分需显式设置 `VLLM_PP_LAYER_PARTITION=32,32,32,30`。这里只模拟调度，不启动 vLLM。

### 非训练验证

在新建目录中执行，示例只生成回放。每个 JSONL 文件必须尚不存在。

```bash
r=$(mktemp -d)
gcc -std=c11 -O3 -ffp-contract=off -fPIC -shared dops_sb3/serving/bifocal_kernel.c -lm -o "$r/native.so"
python -m pytest -q tests/test_continuous.py tests/test_pipeline.py tests/test_bifocal_pipeline.py
python -m dops_sb3.serving.pp_replay "$r/results.jsonl" --workers 4
python -m dops_sb3.serving.pp_fairness "$r" "$r/fair.jsonl" --workers 4
python -m dops_sb3.serving.run_bifocal "$r" --system 2 --model 123b --case 2 4 2 --continuous --original configs/system2_bifocal.json
```

### 8N16P 流水线历史对照

以下说明只对应未配置 serving.pipeline 的旧版批内实现。命令行仅在显式传入 `--legacy-wave` 时回放旧版扩展配置。

- `pipeline.microbatches` 控制微批数上限。BS=8 且全部入选时分成 4 组，每组 2 条请求。单请求不再拆分。设为 1 可回放原整批路径。
- 每段的 TP 计算与段内通信独立计时。相邻段之间各有一条残差链路，同一链路按发送顺序串行。微批在上一跳传完且本段空闲时开始，发送可以和下一微批计算重叠。
- 同一次 forward 内的微批共用动作。末段按微批记录首 token 和完成时间，全部微批结束后才进行下一轮选批。PPO 的决策间隔、状态维度和 PD 归一化规则保持不变。计时取最后一个微批的完成时间，保留填充与排空开销。
- 旧的 8N16P 固定基线与新配置不匹配。训练前需用新配置重算。评估重叠收益时，使用相同微批的串行时间作对照，并另外列出未拆分整批的时间。

## 环境与短测

已有项目虚拟环境时直接激活。新环境在激活后执行 `python -m pip install -r requirements.txt`。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
mkdir -p runs
python -m pytest -q tests/test_system2_profiles.py tests/test_fast_systems.py tests/test_native_bifocal.py tests/test_serving.py tests/test_model_heads.py::test_model_ids_and_pd_normalization
```

以下短测会实际训练。两档都使用独立的训练目录和基线，旧三头模型仅在原实验环境中恢复。

```bash

out=$(mktemp -d runs/smoke.XXXXXX)
python -m dops_sb3.train --smoke --hardware system2_lut32 --variant C7 \
  --model-heads --reward-baseline pd --n-envs 1 --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo"
```

短测省略 `--workloads` 时，每个模型各用 BS 4、输入 128、输出 16，执行两个 rollout。每条短轨迹执行 16 次 forward，PPO 决策 16 次。验收检查参数更新、有限损失、日志和重载回放，结果写入 `verification.json`。

### 1N4P 原生 KV 页表

在独立运行目录编译一次，训练、评估和验收进程继承同一个绝对路径。仅 `system2_lut32` 的单段环境使用此开关，未设置时走 Python 实现。PP4 不读取该动态库。

```bash
kv_dir=$(mktemp -d runs/kv.XXXXXX)
export DOPS_1N4P_KV_LIB="$PWD/$kv_dir/kv_cache_native.so"
gcc -std=c11 -O3 -fPIC -shared dops_sb3/serving/kv_cache_native.c -o "$DOPS_1N4P_KV_LIB"
python -m pytest -q tests/test_native_kv.py tests/test_serving.py
```

16 行一页，按两端有效行掩码和插入顺序回收冗余页。每次 forward 在独立快照中尝试，权重沿用原 LRU，跨端传输仍由 Timeline 计时。需要迁移独占 KV 时，从上一次提交的状态重放本次 forward，当前 episode 后续沿用 Python 路径。下一次 reset 重新启用原生页表。训练期间保留动态库，其他实验可用 `unset DOPS_1N4P_KV_LIB` 关闭。

### 8N16P 原生流水线

在训练源码目录编译并设置动态库路径，训练、验收和导出使用同一环境变量。博雅脚本在计算节点为每个 system2_scale 作业单独编译。

```bash
export DOPS_PP4_LIB="$PWD/pp4.so"
gcc -std=c11 -O3 -ffp-contract=off -fPIC -shared dops_sb3/serving/pp4_kernel.c -o "$DOPS_PP4_LIB"
```

仅用于扩展版双侧热驻留、原生连续组批和逐层共享动作的 PPO。每段合并相同的 KV 页状态，批内复用算子查询，C 内核逐层推进 TP2/TP4 计算和通信时钟。调度、在途提交和完成、忙率、决策时点、奖励仍由原环境处理。取消设置 `DOPS_PP4_LIB` 即可使用 Python 参考实现。PD 和逐节点 Bifocal 沿用原执行路径。

Slurm 断点继续使用 `resume_next` 指向的模型、优化器和采样状态。恢复时按已存动作重放未完成的 episode，每个环境的观测均需与保存值完全一致。

## 生成基线、训练和导出

沿用上面的环境变量。下面是 System 2 的 C7 配置，每轮 128 个环境各采 18 次决策，共 2,304 步。切换到 System 1 时将 `hw` 设为 `system1_lut32` 并重新生成基线。

```bash
hw=system2_lut32
spec=configs/fast_qwen3_288.json
# 扩展版同时改为 hw=system2_scale 和 spec=configs/fast_scale_288.json
out=$(mktemp -d "runs/${hw}_c7.XXXXXX")
python -m dops_sb3.fixed_baselines "$spec" "$out/fixed.json" --workers 64 --hardware "$hw" &&
python -m dops_sb3.train --hardware "$hw" --workloads "$spec" --fixed-baselines "$out/fixed.json" \
  --variant C7 --hidden-size 64 --seed 0 --sampling cost --n-envs 128 --model-heads --reward-baseline pd \
  --ent-coef 0 --total-timesteps 1002240 --final-only --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo" --workers 64 &&
python -m dops_sb3.serving.export_hetinfer "$out/ppo"
```

- 训练与周期评估覆盖同一张网格。按输出长度分组时，每组只有 48 项，无法在组内无重复地选取 128 项。
- 两档均用 `--sampling cost --n-envs 128`。每个模型按 `B × (D − 1) × (P + D/2)` 估计纯 Decode 累计 KV 访问量，均分两档。每档有两个模型各 72 项，每轮采样从同一档中各取 64 项。按各环境的轨迹编号统计，连续 18 轮覆盖全部工况，每个工况出现 8 次。排序不参与奖励。
- 需要独立随机采样时可显式指定 `--sampling random`，不在同一实验目录切换采样或硬件。
- [ServingEnv.step](dops_sb3/serving/env.py) 每个决策段接收一组九位动作。连续含有 Prefill 的批次共用一次决策，包括分块和混合批次。进入纯 Decode 后立即决策，之后每 `min(256, ceil(D / 16))` 个成功的纯 Decode forward 再决策。D 取段首参与 Decode 的请求中最大的目标输出长度。遇到新 Prefill 时提前结束当前 Decode 段。
- 每次 forward 仍独立选批、处理内存和计时。容量回退只缩批重试，沿用当前动作。PPO 奖励为本段累计耗时除以整批 PD 耗时后取负。忙率按上一整个决策段累计设备计算时间，先在同侧 rank 之间取平均，再除以该段时长。
- 同步工况的首个输出来自最后一个 Prefill 分块。BS 8、输入 512、输出 64 的 72 次 forward 分为 17 段，首段 9 次，随后 15 段各 4 次，末段 3 次。训练日志的 `l` 等于 `prefill_decisions + decode_decisions`，`forwards` 单列。旧版逐次决策的训练日志和采样快照应使用原版环境读取。
- 正式训练预算单位为决策。同样的步数将执行更多 forward。RLPlacer 的配置使用 `checkpoint` 和 `state: C7` 或 `state: C9`，按相同的决策段调用单头策略。
- 1N4P 的 PD 与 PPO 使用同一组批规则。混合批的两个子图共享入口时间、容量和通信端口，完成后统一推进请求。训练、续训和验收检查 `pd_execution=same_batch`、`phase_split=false`。旧拆批基线和对应检查点不能混用。PD 时延仅用于奖励归一化和评估。策略观测不含时间比值，在线推理无需 PD 标定表。
- PD 在 NPU 执行 Prefill、PIM 执行 Decode。单条轨迹总奖励为 `−T策略 / T_PD`，加速比为 `T_PD / T策略`。全 NPU、全 PIM 和 PD 共用同一组工况与硬件。
- `--final-only` 保留周期评估和检查点。训练结束后只重放 Final。查看 `summary.json` 中的 `final`，导出的分模型策略位于 `hetinfer/last_model/`。

## C7 和 C9 的对照

两个变体共用同一组热启动 PD 基线。将上面的 `--variant C7` 换成 `--variant C9`，使用新的输出目录。实验的 `experiment.json` 会记录输入顺序。模型编号只用于训练时选头，导出单头后直接输入下表的 7 维或 9 维。

| 位置 | 字段 | 定义 |
| --- | --- | --- |
| 1–2 | 设备忙率 | 上一决策段 NPU、PIM 的平均忙率，首段为零 |
| 3 | KV 长度 | 已到达且未完成的请求的平均历史长度，取 log1p |
| 4–6 | 请求规模 | 完整输入长度、目标输出长度和活跃请求数，分别取 log1p。异长批次用活跃请求的最大输入和最大目标输出 |
| 7 | 阶段 | 纯 Decode 为 1，含 Prefill 为 0 |
| 8–9 | 仅 C9 | 已释放临时工作区后，分别计算 NPU、PIM 的已用容量比例。多段时按各段合计字节计算 |

旧版不同输入宽度的模型继续使用原实验源码。使用新的训练目录，旧版 C8/C10/C22 单头不能直接加载为 C7/C9。

博雅一号使用独立实验目录中的 `source/slurm/fast_state_boya.sh`。脚本默认 `HARDWARE=system2_lut32`、`SAMPLING=cost`、`N_ENVS=128`。扩展版设置 `HARDWARE=system2_scale`。在计算节点生成对应的 `fixed_${HARDWARE}.json`，与 `source/`、`logs/`、`runs/` 同级。按变体、采样方式和种子区分结果。

## 独立回放 Bifocal

[Bifocal](dops_sb3/serving/run_bifocal.py) 在完整计算图上逐节点打分，不经过 PPO 动作接口。每个模型覆盖 4 个 BS，输入与输出长度分别取 128、512、1024、2048、4096。对齐版和扩展版各两个模型，各 200 组。两档 System 2 的正式 `--pd` 均调用 `serving_baselines(..., pd_only=True)`，按 `T_训练同批PD / T_Bifocal` 计算加速比。1N4P 的 `--pd --csv` 仍标为 `node_diagnostic`，同一混合批的两组算子使用相同的 forward 编号。

1N4P 的预热 LRU 由训练端 `prime` 生成。Bifocal 在同一批中逐层、逐节点、逐 TP 分片选择设备，打分只读上批驻留状态。随后按训练端的算子顺序执行完整放置计划。在同一个算子内，先为实际选中的分片申请空间、回收冗余 KV 或驱逐 LRU 权重，再让各物理设备依次从 Host 端口取数，已就绪的设备可开始计算。分片去向不同的计划保留各自的 KV 副本。导出的 Bifocal CSV 记录打分选点的先后，设备时间由执行阶段结算。8N16P 每段先校验双侧驻留上界，按原生组批和四段独立时钟推进。切换版本后同时重建原生库和输入表。

本轮按训练网格整条轨迹的几何平均时延为每个模型选一组参数。见 [system2_bifocal.json](configs/system2_bifocal.json)。Qwen3-4B 和 14B 均取 h=3、Decode 优先按 rank 排序，γ 分别为 0.10 和 0.20。123B 用 h=2、γ=0.20，Decode 比较就绪节点。405B 用 h=1、γ=0，不展开前瞻。四组都关闭固定 Prefill，λ、η、amort_alpha 为 0，plan_hint_max 为 1。

以下命令先生成两套系统的完整输入表，再用 System 2 的 14B 示例核对前两次 forward 的节点顺序、设备和计时。

```bash
r=$(mktemp -d runs/bifocal.XXXXXX)
gcc -O3 -std=c11 -ffp-contract=off -fPIC -shared \
  dops_sb3/serving/bifocal_kernel.c -lm -o "$r/native.so"
python -m dops_sb3.serving.bifocal_inputs "$r/input"
cp configs/system2_bifocal.json "$r/params.json"
python -m dops_sb3.serving.run_bifocal "$r" --system 2 --model 14b --case 1 128 128 --pd
python -m dops_sb3.serving.run_bifocal "$r" --system 2 --model 14b --case 1 128 128 \
  --params "$r/params.json" --check 0 1 --forward 1 --csv "$r/first_decode.csv"
```

下面涉及离线表、CSV、`--check` 和 `--forward` 的旧扩展版命令需要加 `--legacy-wave`。正式扩展版默认走在线队列。

扩展版使用 `--system 2 --model 123b` 或 `--system 2 --model 405b`，分别读取 `system2_scale_123b` 和 `system2_scale_405b` 参数。当前批量核要求 `lambda=eta=0` 且 `h` 为 1 至 6。全程调用 Python 原版打分时，用 `--original "$r/params.json"` 替换 `--params "$r/params.json" --check 0 1`。修改硬件或调度设置后需重新生成输入表。PP4 使用独立的 `scale_steps.npy` 和 `scale_cases.json`，原版 Python 调度器与批量核都按微批逐节点打分。需要重新编译批量核。`--forward` 和 `--check` 对 PP4 指向从零开始的微批计划索引，CSV 中另列所属 forward 和批内编号。
