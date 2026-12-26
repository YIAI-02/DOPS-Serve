# 论文 System 1 / System 2 的 Fast 训练环境

本分支在 `SB3_PPO_MultiModel` 内运行 PPO、PD 和 12 月 23 日起调整的驻留感知 Bifocal。三模型 C8/C22 默认示例采用热启动连续批处理。PPO 和固定基线共用候选行、内存和 Fast 计时。原 Bifocal 保留同步批次对照。`SB3_PPO` 及本文后面的旧实验记录保留供复查。

## 连续批处理的逐节点 Bifocal

`dops_sb3.serving.run_bifocal` 在完整 TP4 图上评分。每次 forward 根据当前实际请求行、设备可用时间和权重、KV 状态重新决定节点顺序和具体设备。Bifocal 和 PD 共用这个分片执行器。它不会调用 PPO 的动作接口或做跨层投票。PPO 训练入口维持原来的共享动作。

早期硬件的逐节点热启动记录在 `runs/fast_aligned_20261225_2107`。六组前瞻参数沿用 `selected.json`，各系统各 300 组。按工况等权平均 `1 − T_Bifocal / T_PD`，System 1 降时 30.75%，System 2 降时 18.09%。`comparison.csv` 和 `summary.json` 给出明细与汇总。

旧硬件网格的运行目录为 `runs/native_serving_20261225_1923`。其中 `results/selected.json` 给出启用前瞻的六组参数，`results/unrestricted.json` 允许选择无前瞻对照，`results/comparison.csv` 记录各工况的时延和计划文件。开启前瞻的完整计划保存在 `placements/`，允许关闭前瞻的组内优胜方案保存在 `unrestricted/`，后者与前者共用相同的文件命名。

每个系统、模型按 80 项调参工况的平均整批降时选择一组参数，另外 20 项用于验证。`results/candidates.csv` 给出各轮候选，`results/summary.json` 给出汇总。启用前瞻的配置不固定 Prefill。两种选参方式均为逐节点计划。

读取已保存的 8B、BS4、输入输出 512 的首个 Decode 计划可运行

```bash
r=runs/native_serving_20261225_1923
python -m dops_sb3.serving.run_bifocal "$r" --system 1 --model 8b --case 4 512 512 \
  --saved "$r/placements/1_8b_4_512_512.npy" --forward 4 --csv "$r/first_decode.csv"
```

完整计划的行是 forward，列是提交次序。每项右移 4 位得到 `input/s1_8b.json` 中的节点索引，低 4 位是该文件 devices 中的物理设备编号，8 为 collective，15 为未出 token 时跳过的末层尾部。CSV 导出自动跳过空节点。

全程调用 Python 原版 `BifocalScheduler.schedule` 可以用 `--original "$r/results/selected.json"` 替换 `--saved` 及其文件名。此路径继续使用相同的内存与计时接口，每一步都由 Python 打分，适合校验单个工况。批量核用 `--params`，允许关闭前瞻时使用 `"$r/results/unrestricted.json"`。

生成新输入、编译和复跑可使用独立目录。参数只用于相同的 Qwen3 LUT32 TP4 系统。脚本从本目录执行。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=runs/native_serving_20261225_1923
t="runs/bifocal_replay_$(date +%Y%m%d_%H%M%S)"
mkdir "$t"
python -m dops_sb3.serving.bifocal_inputs "$t/input"
gcc -O3 -std=c11 -march=native -ffp-contract=off -fPIC -shared \
  -o "$t/verified.so" dops_sb3/serving/bifocal_kernel.c -lm
python -m dops_sb3.serving.run_bifocal "$t" --system 1 --model 8b --case 4 512 512 --pd
python -m dops_sb3.serving.run_bifocal "$t" --system 1 --model 8b --case 4 512 512 \
  --params "$r/results/selected.json" --check 4 --forward 4 --csv "$t/first_decode.csv"
```

批量核实现了原始打分在 `lambda=eta=0`、H 为 1 至 6 和 ND 下的特化，`--check` 在所列 forward 调用 Python 原版 `BifocalScheduler.schedule` 核对顺序、设备及时延。输入限本次同时到达的等长网格。按实际 rank 维护 LRU、16 行 KV 页及工作区，生产者就地写 KV，消费者补缺行。该网格最坏情况也能放下单卡负责的所有 KV、工作区和一个权重。其他容量如需迁移唯一 KV 或回滚缩批，应使用支持相应准入路径的执行器。两个入口的 PD 执行粒度不同，比较时使用各自同一执行器内的 PD。

## 选择系统

**生成基线、训练与热回放时，System 1 统一传 `--hardware system1_lut32`，System 2 统一传 `--hardware system2_lut32`。** `system2`、`system2_vector32`、`system2_lut32` 均使用四块 NPU 和四块 PIM，两侧均为 TP4。三个选项分别沿用原 Roofline、向量公式和分算子查表计时。旧 1N4P 的基线、训练模型和断点应留在原运行目录。

| 参数 | System 1 | System 2 |
|---|---|---|
| 命令行选项 | `--hardware system1` | `--hardware system2` |
| 配置 | [system1.json](configs/system1.json) | [system2.json](configs/system2.json) |
| NPU | 310P3，FP16，70 TFLOP/s，204 GB/s，44,278 MiB | 4 块 PyTorchSim NPU，BF16，每块 61.60384 TFLOP/s，240 GB/s，16 GiB |
| PIM | 2 颗双核 MPW，每核一个 rank | 4 颗单核 8 通道 ATLAS，每颗一个 rank |
| 每 PIM rank | 0.6144 TFLOP/s，153.6 GB/s，1.8 GB | 0.9048064 TFLOP/s（512 MAC/周期），512 GB/s，8 GiB |
| 四个 PIM rank 合计 | 2.4576 TFLOP/s，614.4 GB/s，7.2 GB | 3.6192256 TFLOP/s，2,048 GB/s，32 GiB |
| 传输 | 每方向 128 GB/s、每次 1 µs。固定批次卡外共享 MPW 端口，连续批次按 Het-Infer 的 rank 端口排队 | 全双工交换端口，每方向 128 GB/s、每次 1 µs |

System 2 使用 4N4P。单卡 240 GB/s、两套系统的启动与互连均为实验设定。原 PyTorchSim 481.28 GB/s 下拟合的 70% 矩阵访存系数仅由 `system2_lut32` 继承。对照 Het-Infer 时需核对 HBM 配置、独立时序缓存、链路和计算启动口径。旧的基线和预生成算子表只适用于原硬件。

**训练与部署对齐。** 旧版 System 2 额外给每个 PIM 算子加了 10 µs。Qwen3-4B、BS4、输入 32、输出 2、NPU Prefill 后，512 个 Decode 放置的平均绝对百分比误差为 31.76%。只去掉这项开销后降至 6.47%。旧诊断在 `runs/fast_aligned_20261225_2107`。当前 `system2_lut32` 对 ATLAS 追加 0 µs，NPU 公式路径保留 1 µs，读取完整仿真周期时不再加启动。必须重新生成同配置 PD 及 Bifocal 表，不能沿用旧的 18.09% 结果。

System 2 的连续批次使用 `fast_model.serving_cycles`。表中是 PyTorchSim 240 GB/s 和 ATLAS PIM2 的单 rank 仿真周期，除以设备 MHz 即为微秒。按模型隐藏宽度、算子和行数取值，W3 与同形 W1 共表。每一行数都指实际参与该算子的行数，末层和输出头只统计实际出 token 的请求。

- NPU 的 Q/K/V/O/W1/W3/W2 在 4、128 行间线性插值，4 行以下用最近点。超过 128 行，以 128 行周期为起点，剩余行按 80% 算力、70% 带宽的 Roofline 增加计算和激活时间，避免重复收取权重读取和启动。LM Head 只在已标定的 4 行使用对应周期。PIM 矩阵仍按 95% 算力、90% 带宽估计。
- 两侧 Q/K 归一化及 RoPE 合计，分别跟随 Q/K。环形通信后执行本地 Reduce Add。残差 Add 和 Prefill 的归一化、SwiGLU 使用同一组行数表。Decode 的归一化和 SwiGLU 继续用密集的 BS 查表。原版 Bifocal 只汇总节点开销，逐节点打分独立于 PPO。
- `attention_per_request` 按每条请求执行矩形 QK、Softmax、SV。因果掩码不减少这条后端路径的 GEMM 工作量。不同设备上的 QK 和 SV 可跨请求重叠。同形请求共享成本查询，仍然逐条计时。
- System 1 保留原来的 310P3 和 MPW 计时。Het-Infer 的 PIM1 尚未接通，不能据此宣称 System 1 的混合推理已校准。

**计时**　本地 Roofline 算子耗时为 `max(F / (u_c × P), B / (u_m × BW)) + launch`。P 用 FLOP/s，BW 用 B/s。B 含本地权重读取和激活读写。权重命中只免去外部加载。相同形状的算子在一次 forward 内共用本地耗时，排队、驻留和逐出逐次计算。

- `fast_model.utilization` 是默认算力和本地带宽利用率，均为 0.9。仅查表版本用 `fast_model.matmul_utilization` 覆盖 Prefill 和 Decode 中的 Q、K、V、O、QK、SV、FFN W1/W2/W3 和 LM Head。两项系数分别为 `compute` 和 `bandwidth`。不改动向量查表、独立 KV 写入、权重传输或互连开销。
- `system1_lut32` 的 NPU 为 80% / 90%，PIM 为 50% / 90%。`system2_lut32` 的 NPU 为 80% / 70%，PIM 为 95% / 90%。这些是矩阵计时系数，峰值硬件配置不变。
- `fast_model.launch_us` 在公式路径按计算分片收取，NPU 为 1 µs，PIM 为 10 µs（`system2_lut32` 为 0 µs）。KV 读写、数据传输和 AllReduce 不另加计算启动。链路启动 1 µs。固定批次保留加载重叠系数 1、0.5。连续批次由端口与依赖决定重叠。
- 三个模型用 `qwen3-4b`、`qwen3-8b`、`qwen3-14b`。包括全部 decoder 层、末位置归一化和按词表 TP4 的 LM Head，不含输入 embedding 和采样。矩阵权重、激活与 KV 用 16 位。归一化权重用 32 位，Q/K 归一化并入投影，每个 rank 各存一份缩放向量。QK 和 SV 可分开放置。System 1 的四个分片共用一块 NPU。System 2 的分片 j 只能在 NPU j 和 PIM j 之间选择，固定批次把 K/V 写入 PIM j，连续批次按生产和消费位置管理。PPO 保留九个决策，末归一化和输出头跟随 FFN_W2。
- 历史同步批次的 C8/C22 输入为 10/24 维（System 1）和 13/27 维（System 2）。连续批次对应 9/23 和 12/26 维。训练时另外追加一维模型 ID 路由，导出后去掉。
- 带有 `serving` 的工况按到达轨迹训练，每次 forward 重新决策。未设置该字段的历史工况仍按同步批次从冷态开始，默认每四个 Decode token 重选一次放置。

## Decode 分算子查表

使用 `--hardware system1_lut32` 或 `--hardware system2_lut32`。两者沿用 TP4 和 4 × 8 GiB 的 PIM 容量。PPO、PD、Bifocal 共用计时入口。原有公式配置和已保存的运行目录保留，切换计时后须在新配置下生成对应基线。

- [System 1](configs/system1_lut32.json) 在 `fast_model.decode_lut` 内记录微秒。310P3 只有 1 个目标形状有直接记录，MPW 有 5 个。每设备 40 个表项中的其余点由同设备 `system1_vector32` 参数离线估计，直接观测点列在各自的 `reference_us`。两者的分片 Softmax 均缺直接观测，使用 KV 1 与 8192 两个估计端点。
- [System 2](configs/system2_lut32.json) 在同一位置保存 PyTorchSim 和 ATLAS 各 208 个仿真周期。PyTorchSim 以 940 MHz 换算，Softmax 按 KV 能否被 128 整除分组。ATLAS 单 rank 以 883.6 MHz 换算，Softmax 直接使用 23 个 KV 点。ATLAS 的工作量为 RMSNorm 5N、SwiGLU 6N、Softmax 向量代理 5N，N 为元素数。
- Decode 的 LN 和 FinalNorm 按隐藏宽度、SwiGLU 按分片 FFN 宽度选表，按实际 BS 插值。Softmax 按等长组的分片 Q 头数选表，先按 KV 插值，再按组内 BS 插值。BS 表点为 1、4、8、16。表内线性插值，越界取最近端点。已验证网格为 BS1 至 16、KV 129 至 8192 内的抽样点。
- 旧 Decode 表的公式为 `launch_us + max(查表本体微秒, 本地读写字节 / (0.9 × 带宽GB/s × 1000))`。完整仿真周期表的用法见上方“训练与部署对齐”。

## 可选的逐设备 Decode 公式

`--hardware system1_vector32` 和 `--hardware system2_vector32` 分别使用 [System 1](configs/system1_vector32.json) 和 [System 2](configs/system2_vector32.json) 的 4 × 8 GiB PIM 实验配置。PPO、固定策略和 Bifocal 使用相同的后端。默认 `system1`、`system2` 保持原有容量和 Roofline 计时。

仅对 Decode 的 LN（含 FinalNorm）、Softmax、SwiGLU，按每个实际分片或等长请求组估算。三个算子共用设备的 `fast_model.decode_vector` 参数。令 R 为行数（Softmax 为当前组 BS 乘本分片 Q 头数，其余为 BS），F 为该节点已有工作量。时间单位为 μs。

```text
groups = ceil(R / parallel_rows)
body = fixed_us + groups * (per_group_us + per_1024_ops_us * F / (1024 * R))
total = launch_us + max(body, local_memory_us)
```

本地带宽利用率仍为 0.9。设备本体不重复乘利用率。NPU、PIM 启动各为 1、10 μs。矩阵乘、Prefill、残差 Add 和通信不变。新配置沿用同容量对照的参数，重新评测时需要同配置基线。

这是小样本拟合的实验选项。310P3 按八行并行近似，原始 Decode 仅有 BS1，分片 SwiGLU 和 Softmax 需要补测。MPW 只有原始 RTL 的归一化与单个激活点，PyTorchSim 为算子时序记录，两者的独立 Softmax 均为外推。ATLAS 的独立 Softmax 使用等效向量工作量。不要据此声称真实设备或端到端精度。

## 三模型 PPO 热启动训练

System 2 的 512 MAC 正式训练使用 [system2_lut32.json](configs/system2_lut32.json) 和 [fast_qwen3_432.json](configs/fast_qwen3_432.json)。两组设备均为 TP4，NPU 每片 240 GB/s、16 GiB，PIM 每片 512 GB/s、8 GiB。每个 PIM 的矩阵峰值为 0.9048064 TFLOP/s。部署回放时将互连设为 128 GB/s、1 µs。

正式工况按 [原 432 组训练配置](configs/multimodel432.json) 的顺序逐行对应，三个模型换成 Qwen3-4B、8B、14B。每个模型均覆盖 BS 1、4、8、16，输入和输出长度各取 64、256、512、1024、2048、4096。全部 432 组用于训练和周期评估，无单独留出。连续批处理按 forward 决策，不使用旧版 256 的动作刷新上限。热启动时双侧预热权重，KV 初始为空。PPO 按每次 forward 决策，PD 奖励使用连续批处理执行器重新生成的基线。正式 C8 训练固定使用 64 个并行环境，每个环境每轮采样 36 步，共 2304 步。下列命令在本目录、已激活项目环境时运行。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
hw=system2_lut32
spec=configs/fast_qwen3_432.json
out="runs/s2_atlas512_c8_seed0_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
python -m dops_sb3.fixed_baselines "$spec" "$out/fixed.json" --workers 64 --hardware "$hw" &&
python -m dops_sb3.train --hardware "$hw" --workloads "$spec" --fixed-baselines "$out/fixed.json" \
  --variant C8 --hidden-size 64 --seed 0 --n-envs 64 --model-heads --reward-baseline pd \
  --ent-coef 0 --total-timesteps 1002240 --final-only --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo" --workers 64 &&
python -m dops_sb3.serving.export_hetinfer "$out/ppo"
```

### 小规模验证

[fast_qwen3.json](configs/fast_qwen3.json) 是等长请求示例，[fast_serving_trace.json](configs/fast_serving_trace.json) 包含错峰到达的长短请求。二者都走 `dops_sb3/serving/`，覆盖 Qwen3-4B、8B、14B。示例用于短测，正式实验需要另选轨迹与训练预算。以下命令在本目录执行，修改硬件、请求、冷热或调度参数后重新生成基线。

```bash
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
hw=system2_lut32
spec=configs/fast_serving_trace.json
out="runs/${hw}_serving_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
python -m dops_sb3.fixed_baselines "$spec" "$out/fixed.json" --workers 3 --hardware "$hw"
python -m dops_sb3.train --hardware "$hw" --workloads "$spec" \
  --fixed-baselines "$out/fixed.json" --model-heads --reward-baseline pd \
  --variant C22 --hidden-size 88 --seed 0 --n-envs 3 --smoke --out "$out/ppo"
python -m dops_sb3.verify_run "$out/ppo" --workers 2
```

### 请求、内存和奖励

- `serving` 中 `batch=16`、`budget=512`、`chunk=128` 分别是最大请求数、每次 forward 的总 token 预算和单条 Prefill 的块长。工况可以用 `batch/prefill_len/decode_len` 表示同时到达的请求，也可按示例写 `trace_id/requests`。每条请求有唯一的 `request_id`、到达毫秒 `arrival_ms`、`input_length` 和 `output_length`。不同模型分别组批。
- 调度顺序为 Decode、未结束的 Prefill、新请求。最后一块 Prefill 产生首 token，输出 D 个 token 再跑 D−1 次 Decode。失败时丢弃本次内存和时间线，去掉最后一行后重新决策，仅记录一次零耗时的延后。单条也放不下时直接报告容量错误。
- KV 在 K/V 生产侧按 16 token 分块，按需向 QK/SV 的设备补齐缺行。先回收冗余副本，再按 LRU 淘汰权重，再迁移未锁定 KV。工作区在 forward 结束时释放，完成请求的 KV 同时回收。TP 组内等分，按每个 rank 限额检查。System 1 一块 NPU，System 2 四块 NPU。
- `warm=true` 为默认值。每个模型在两侧各跑一条输入、输出均为 1 的请求，经同一内存管理器建立权重快照，释放 KV。每条轨迹从同样的快照副本开始，轨迹内跨请求保留权重。初始加载只计入 `warmup_s`。命中后仍计算本地读权重和算子开销，装不下或被淘汰的权重在缺失时重新计 Host 传输。设 `warm=false` 可复测空缓存。不同轨迹或模型之间不共享可变缓存。
- PPO 使用 C8 或 C22、多头和 PD 奖励。输入依次是上次已完成 forward 的 NPU、PIM 忙率，候选行的历史总长、输入 token 总数、出 token 行数、请求数（各取 log1p），C22 再追加 14 项权重驻留。PD 总时延只用于奖励和指标，避免向策略泄漏后续请求。旧版含时间特征的策略需要重新训练。
- PD 对混合候选先提交 Decode 到 PIM，再提交同批 Prefill 到 NPU。两次开销都计入 PD 基线。每步奖励为负的耗时增量除以同轨迹同初态 PD 总时延，从首次到达到最后完成。热态 `speedup` 为 PD 时延除以策略时延。TTFT 和端到端延迟为请求均值，TPOT 排除只输出一个 token 的请求。
- `train.monitor.csv` 记录每条轨迹的 `weight_load_B`、`forwards` 和 `admission_deferrals`。在 `summary.json` 的 `final.workloads` 查看实测轨迹的模拟耗时、`traffic_B`、`cache_stats`、`peak_bytes_per_rank` 和 `warmup_s`。轨迹工况的 batch 为请求总数，两个长度为最大值，仅用于报告和排序。
- 运行 `python -m pytest -q tests/test_serving.py tests/test_fast_systems.py tests/test_native_bifocal.py tests/test_bifocal_admission.py` 核对接口、调度、内存和计时。

### 导出到 Het-Infer

```bash
python -m dops_sb3.serving.export_hetinfer "$out/ppo"
# 需要部署周期评估最优策略时，显式选择对应文件。
python -m dops_sb3.serving.export_hetinfer "$out/ppo" --checkpoint best/best_model.zip
```

按模型选择 `hetinfer/last_model/qwen3-4b.zip` 等文件，或 `hetinfer/best_model/` 下对应文件。导出保留共享 MLP、选定的动作头和价值头，文件为标准 SB3 PPO，部署机无需安装 DOPS。只用于推理，续训使用原多头模型。动作位依次为 Q、K、V、QK、SV、O、W1、W3、W2，0 为 NPU，1 为 PIM。Het-Infer 的 `--state` 必须对应训练变体，省略 `--pd-reference`。

Het-Infer 原版 MICRO 配置是 481.28 GB/s。仅设置 `--bandwidth 128 --launch 1` 只会改交换链路。System 2 需另选 8 通道 1875 MT/s、16 GiB 的 240 GB/s 配置和独立缓存。验证机隔离目录 `/home/jiaqiy/workspace/Het-Infer/runs/dops-transfer-1225-2135/system2` 包含这一配置及固定预热路由，上级目录的 `system2.patch` 记录了相对原版的改动。14B 的 10 头、32×32 因果 Softmax 在该验证目录使用 64 行分块，原默认分块编译失败。未推送或替换现有 Het-Infer 版本。

两边需要使用相同请求、模型、TP、batch、budget、chunk 和热态。容量允许时用独立的两步预热轨迹和 `--warmup-route 000000000,111111111` 在两侧建立驻留，确认无存活 KV。容量不足时逐项核对初态，缺页必须计费。默认 `fast_qwen3.json` 取 chunk 128，核对周期的独立短轨迹取 32，两组开销不可直接混用。

## 历史固定批次对照

在独立工作树的 `SB3_PPO_MultiModel` 中使用项目已有的 Python 环境。以下为短测，正式训练请另选工作量和预算。旧版单模型默认使用 [Qwen3-4B](configs/fast_qwen4b.json)。[三模型示例](configs/fast_qwen3_fixed.json) 覆盖 BS4、P128、D16。每次运行使用新目录。对论文系统始终显式传入 `--hardware`，Bifocal 热回放脚本省略该选项时默认仍为 ATLAS 16 通道硬件。

```bash
source ../../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
python -m pytest -q tests/test_fast_systems.py
for hw in system1_lut32 system2_lut32; do
  root="runs/${hw}_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$root"
  python -m dops_sb3.fixed_baselines configs/fast_qwen3_fixed.json "$root/fixed.json" --workers 1 --hardware "$hw"
  python -m dops_sb3.train --hardware "$hw" --workloads configs/fast_qwen3_fixed.json \
    --fixed-baselines "$root/fixed.json" --model-heads --reward-baseline pd \
    --variant C8 --hidden-size 64 --seed 0 --n-envs 3 --smoke --out "$root/ppo"
  python -m dops_sb3.verify_run "$root/ppo" --workers 2
  for size in 4b 8b 14b; do
    python -m dops_sb3.bifocal_warm_search --hardware "$hw" --model-variant "qwen3-$size" \
      --case 4 128 16 --workers 3 --ppo-run "$root/ppo" --out "$root/compare_$size"
  done
done
```

`--ppo-run` 可省略。指定时按完整工况取 Final 动作并核对冷态时延。PD、PPO 和 Bifocal 均从空缓存开始，固定计划跑一轮冷启动和三轮热启动。每轮释放 KV、保留权重，三轮热态 Prefill 加完整 Decode 的均值写入 `compare_<size>/all.csv`。主机规划和策略推理耗时不计入模拟时延。

### 容量准入与六组热启动参数

等长、同时到达的请求可以使用 `--admission`。每个 PIM rank 先留出一个 LM Head 权重分片和这一批的输入输出，再按 16 token 分块的完整 KV 预算计算可以同时执行的请求数。PD 和 Bifocal 按相同顺序分批。完成一批后释放 KV，权重缓存和时钟跨批保留。所有子批次合计为一轮，输出 `all.csv` 中的 `sizes` 和整轮时延。省略此选项仍使用固定 BS。该入口支持论文系统上的 PD 和驻留感知 Bifocal。

`bifocal_warm_search` 按 `--hardware` 和 `--model-variant` 选择 `configs/fast_bifocal/` 中的参数，向量公式复用同系统基础配置的候选。显式传入 `--candidates` 可覆盖选择。历史 `bifocal_warm` 的 C78 对照保留原参数。

- `rank_first_decode=true` 只在 Decode 先按向上秩从就绪节点中选一个，再用 Bifocal 前瞻评分选设备。
- `fixed_prefill=true` 与 PD 共用 NPU Prefill，Decode 继承同一批次的 KV 和权重状态。System 2 的三组参数采用该设置。省略或设为 `false` 时，Prefill 仍由 Bifocal 联合选择。两个开关只作用于 Bifocal，不改变 PPO 的动作或 PD 奖励。

```bash
hw=system2
size=8b
python -m dops_sb3.bifocal_warm_search --hardware "$hw" --model-variant "qwen3-$size" \
  --admission --candidates "configs/fast_bifocal/${hw}_${size}.json" \
  --case 4 128 128 --workers 2 --out "runs/compare_${hw}_${size}_$(date +%Y%m%d_%H%M%S)"
```

这里的准入仅用于整批 Prefill 与单步 Decode 的比较，未改变 PPO 的训练和奖励。

### 矩阵乘标定后的查表配置

下面的命令重算 System 2 的 PD 和 Bifocal。换为 `system1_lut32` 可以复核 System 1。

```bash
hw=system2_lut32
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
for size in 4b 8b 14b; do
  python -m dops_sb3.bifocal_warm_search --hardware "$hw" --model-variant "qwen3-$size" \
    --case 4 128 128 --workers 2 --out "runs/compare_${hw}_${size}_$(date +%Y%m%d_%H%M%S)"
done
```

下表记录 2026-12-25 更改启动、互连及 NPU 带宽前的固定批次实验。旧硬件调参使用每组 80 项选参、20 项验证。每组固定一套参数，按三轮热启动的平均整批时延计算逐工况降时，再将 100 项等权平均。均使用 `rank_first_decode=true`、`lambda=0`、`plan_hint_max=1`、`eta=0`。

| 系统 | Qwen3 | h | gamma | amort_alpha | 相对 PD 平均降时 |
|---|---|---:|---:|---:|---:|
| System 1 | [4B](configs/fast_bifocal/system1_lut32_4b.json) | 5 | 0.4 | 0 | 28.43% |
| System 1 | [8B](configs/fast_bifocal/system1_lut32_8b.json) | 5 | 0.4 | 0 | 27.81% |
| System 1 | [14B](configs/fast_bifocal/system1_lut32_14b.json) | 5 | 0.4 | 0 | 34.11% |
| System 2 | [4B](configs/fast_bifocal/system2_lut32_4b.json) | 4 | 1.0 | 0 | 18.43% |
| System 2 | [8B](configs/fast_bifocal/system2_lut32_8b.json) | 6 | 0.1 | 0.35 | 20.17% |
| System 2 | [14B](configs/fast_bifocal/system2_lut32_14b.json) | 5 | 0.575 | 0.45 | 32.53% |

System 2 采用固定 Prefill 的 4N4P 主对照，300 项平均降时 23.71%。PD 有 20 项热态 Decode 平均每步重载至少 1 GB 权重，其余 280 项平均降时 18.92%。System 2 明细见 `runs/lut32_4n4p_20261225_1601/results/comparison.csv` 的 `red` 列。System 1 明细及旧 1N4P 结果见 `runs/lut32_matmul_bifocal_20261225_1441/results/all_600.csv`。

---

# 历史实验记录

本分支的 TP2 和 ATLAS 16 通道配置也改用固定 90% 利用率和 5/10 µs 启动开销。下方旧结果采用原计时参数，按原口径复现请用 `codex/bifocal-atlas16-tp4`。旧训练、基线和回放文件请与当前计时配置分开使用。

## 2026-12-24 · Prefill 和 Decode 分别选择前瞻参数

[分阶段扫描](dops_sb3/bifocal_phase_grid.py) 复用下文的 Qwen3-4B FP16、TP4、310P3 与四颗 ATLAS 的 Fast 环境和驻留规划。一次冷启动预热后，按三次固定计划的 Prefill 加完整 Decode 热均时延排序。保留 QK 与 SV 独立分配、KV 释放、缓存逐出和再次加载。未包含嵌入层、输出头或采样。

- 两阶段分别从 S007 (h=3, γ=0.15)、R012 (2, 0.05)、R016 (2, 0.2)、R023 (2, 0.8) 选择。λ=0.25、plan_hint_max=3、eta=1、amort_alpha=1。候选必须实际调用前瞻，R000 (2, 0) 与 PD 只做对照。
- 每个工况先用四组参数各生成一整套计划，再交叉选择 Prefill 和每 4 个 token 一段的 Decode 计划。保留每段的物理分配及执行顺序。混合计划从空缓存重新跑完整四轮，不直接相加各阶段原有时延。换 Prefill 后没有重新搜索依赖其缓存状态的 Decode 计划。
- 52 个工况覆盖 D16 的 40 个网格点、D32 的 10 个输入边界点，以及 BS4、输入 128 的 D32 和 D64。复用了同配置的 40 份 R016 和 42 份 R000，所有 PD 时间和流量记录都与复测一致。共评估 208 份同参数和 624 份混合计划。对各工况的最快前瞻计划，用另一逐节点执行入口核查 4,432 个阶段，时间和加载字节一致。

| 前瞻参数 | 快于 PD | 快于 R000 | 等权平均降幅 vs PD | 等权平均降幅 vs R000 | 合计降幅 vs PD | 合计降幅 vs R000 |
|---|---:|---:|---:|---:|---:|---:|
| 两阶段固定 R023 | 52/52 | 7/52 | 23.59% | −4.51% | 34.51% | 12.74% |
| 每个工况从 16 组中选最快 | 52/52 | 7/52 | 24.81% | −2.90% | 35.00% | 13.38% |

等权平均先算每个工况的相对降幅再取平均，合计降幅用每个工况各跑一次的总时延计算。选择和比较使用同一批工况，尚未做留出验证。R023 是这次扫描中两种口径下最好的固定组合。相对每个工况从四组同参数方案中选最快，允许两阶段异参在 29 个工况继续缩短时延，52 个工况降幅平均 1.00%。

七个超过 R000 的点都使用 R023 / R023，包含 BS16、输入 1024 的 D16，以及 BS4、8、16、输入 2048 的 D16 和 D32。BS4、输入 2048 的 D16 仅快 0.095%。BS16、输入 2048、生成 32 的热均时延为 3,530.42 ms，R000 为 5,527.98 ms。这些工况恰好是 R000 在热启动时仍有权重重载的全部七个点。BS16、输入 2048 时，R000 每轮分别重载 17.33 GB (D16) 和 21.72 GB (D32)，R023 均为零。分配和执行顺序也发生变化，不能把全部差距直接归因于重载。若不计 BS16、输入 2048 的两点，逐工况选优较 R000 的合计降幅仅为 0.25%。这组实验不支持将长输入大批次的结果推广到所有请求。

### 从空目录复现

在 `SB3_PPO_MultiModel` 中用 Bash 执行。以下命令完整生成所有来源，保留默认调度器和原有实验目录。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cases=(--case 4 128 32 --case 4 128 64)
for b in 1 2 4 8 16; do
  for p in 16 32 64 128 256 512 1024 2048; do cases+=(--case "$b" "$p" 16); done
  for p in 16 2048; do cases+=(--case "$b" "$p" 32); done
done
for group in lookahead_scan resident_active resident_fixed; do
  python -m dops_sb3.bifocal_warm_search --resident --workers 24 \
    --candidates "configs/bifocal_${group}.json" --out "artifacts/repro_${group}" "${cases[@]}"
done
python -m dops_sb3.bifocal_phase_grid --workers 24 --out artifacts/repro_look_pairs \
  --sources artifacts/repro_lookahead_scan artifacts/repro_resident_active artifacts/repro_resident_fixed \
  --prefill S007 R012 R016 R023 --decode S007 R012 R016 R023
```

`all.csv` 为每个工况每种组合的三轮明细，`best_by_case.csv` 为逐工况选优结果，`comparison.csv` 汇总固定组合与逐工况选择。固定组合按 52 个工况相对 R000 的平均降幅排序。

## 2026-12-24 · 容量约束下的 Bifocal 热启动搜索

目标是同一工况固定分配后，三个独立热批次的 Prefill 加全部 Decode 的平均时延。第 0 批只预热，冷启动时延不参与排名。Qwen3-4B FP16，36 层，TP4，seed 0，采用 [310P3 和四颗 ATLAS 的 Fast 模拟环境](configs/atlas16_tp4.json)。以下均为模拟时延，不含主机搜索、嵌入层、输出头和采样。

[驻留规划](dops_sb3/bifocal_resident.py) 用设备当前的缓存预算和扣除 KV、激活、已有权重后的剩余空间判断每个副本。同一权重可以同时驻留在多台设备。可容纳的副本首次放置时，向上排序、最早结束时间、前瞻、复用和摊销偏置都按命中处理。设备端计算、激活通信、集合通信和 KV 仍计时。前瞻沿用原版轻量预测，逐设备扣除链内新增副本，不能预知未来激活峰值。放不下或被逐出后再次访问时，仍走原缓存逻辑。

[真实回放](dops_sb3/bifocal_warm.py) 从独立空缓存开始，保留 Host 权重来源和正常的容量、逐出及重载开销。每批使用同一份 Prefill 和每 4 步一份的 Decode 设备分配与执行顺序。批间释放请求 KV，保留设备权重和时钟。QK 与 SV 可分开。PD 采用相同批次与硬件，Prefill 在 NPU，Decode 在四颗 PIM。

### BS4、输入 128、生成 16

| 计划 | 冷启动 ms | 热 Prefill ms | 热 Decode ms | 热均 ms | 较 PD 时延降幅 |
|---|---:|---:|---:|---:|---:|
| PD | 294.847 | 70.721 | 51.524 | 122.245 | 0 |
| 原版共用参数 B066 | 632.516 | 63.819 | 75.808 | 139.626 | −14.22% |
| 驻留规划 R000，关闭前瞻 | 444.249 | 49.198 | 50.431 | 99.629 | 18.50% |
| 驻留规划 R016，开启前瞻 | 282.181 | 52.573 | 53.829 | 106.402 | 12.96% |
| 驻留规划 S007 Prefill 和 R016 Decode，均开启前瞻 | 283.507 | 50.209 | 53.829 | 104.038 | 14.89% |

分别扫描 [40 组](configs/bifocal_resident_a.json) 和 [36 组](configs/bifocal_resident_b.json)，其中 74 组快于 PD。前瞻深度取 2、3、4，gamma 取 0 至 1 内的 40 个值，lambda 取 0、0.25、1、4，提示上限取 1、3、5、8。两阶段分别按热均值选出前五份不同计划，组合后重新回放 25 组。以上均为本次候选集内的结果。

R000 的 h、gamma、lambda、plan_hint_max、eta、amort_alpha 依次为 2、0、0.25、3、1、1。gamma 为 0 时走原版 HEFT 优先级分支。S035 将最后两项设为 0，在本工况生成完全相同的分配和顺序。R016 仅把 R000 的 gamma 改为 0.2，S007 使用 h=3、gamma=0.15。R000 的 Prefill 有 35/144 组 QK 与 SV 使用不同设备。第 0 批结束后设备合计保留 24,462,622,720 字节权重副本，三轮均无权重重载。

### 固定参数复测

每个工况按相同参数独立生成计划，随后固定回放。D16 网格涵盖 BS 1、2、4、8、16 和输入 16 至 2048 的 8 个二次幂长度。42 个工况另含 BS4、输入 128 的 D32 和 D64，包含参考点。

| 参数与工况 | 快于 PD | 各工况降幅算术平均 | 每个工况各执行一次的合计时延降幅 |
|---|---:|---:|---:|
| R000，D16 网格 | 40/40 | 27.99% | 27.77% |
| R016，D16 网格 | 40/40 | 23.13% | 31.22% |
| R000，全部 | 42/42 | 27.20% | 27.44% |

R000 在 42 个工况中 Prefill 全部快于 PD，Decode 有 38 个更快。总时延降幅最小为 BS4、输入 128、D64 的 9.34%，最大为 BS4、输入 2048、D16 的 39.44%。有 4 个工况在热批次重载权重，其中 BS16、输入 2048、D16 每轮重载 17.33 GB，时延仍比 PD 低 14.02%。用独立逐节点执行入口核对 R000 与 PD 的 6,224 个步骤，时延及权重加载字节逐步一致。

D16 的 40 个工况中，R000 与 R016 一对一比较时，R000 在 38 个工况更快。另两个都是输入 2048 的大批次。对这两点补做两种 Prefill 与两种 Decode 的四种组合，从空缓存重新评估。BS8 最快的是 R000 Prefill 和 R016 Decode，热均 1,780.772 ms，较 PD 降低 39.27%。BS16 最快的是两阶段都用 R016，热均 3,584.085 ms，较 PD 降低 38.37%，热启动无权重重载。表中的汇总始终使用各自固定的一组参数。

### 复现

在 `SB3_PPO_MultiModel/` 下运行 Bash。每次使用新的输出目录。省略 `--resident` 保留原版调度。每组输出保存参数、分阶段分配与顺序、四轮逐步计时和权重流量。

```bash
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for stage in a b; do
  python -m dops_sb3.bifocal_warm_search --resident --workers 24 \
    --candidates configs/bifocal_resident_${stage}.json --out artifacts/repro_${stage}
done
python -m dops_sb3.bifocal_pair --sources artifacts/repro_a artifacts/repro_b \
  --top 5 --workers 12 --out artifacts/repro_pairs

cases=()
for b in 1 2 4 8 16; do
  for p in 16 32 64 128 256 512 1024 2048; do cases+=(--case "$b" "$p" 16); done
done
python -m dops_sb3.bifocal_warm_search --resident --workers 24 \
  --candidates configs/bifocal_resident_fixed.json --out artifacts/repro_grid \
  "${cases[@]}" --case 4 128 32 --case 4 128 64
python -m dops_sb3.bifocal_warm_search --resident --workers 24 \
  --candidates configs/bifocal_resident_active.json --out artifacts/repro_active "${cases[@]}"
for b in 8 16; do
  python -m dops_sb3.bifocal_pair --sources artifacts/repro_grid artifacts/repro_active \
    --top 2 --case "$b" 2048 16 --workers 5 --out artifacts/repro_long${b}
done
python -m pytest -q tests/test_bifocal_resident.py tests/test_bifocal_warm.py tests/test_atlas16.py
```

## 2026-12-24 · 原版 Bifocal 固定分配后的热启动参数搜索

本节只比较同一工况下第 1 至 3 轮的单批平均时延，值越小越好。第 0 轮从空权重缓存开始，生成一次 Prefill 及各个 Decode 段的计划，随后三轮各自使用同样规模的新请求。每轮清空上一批的 KV，沿用各物理设备的权重缓存，复用第 0 轮各阶段的算子分配和执行顺序。时延按每轮实际缓存状态重新计算。每组参数各自初始化，seed 为 0，Decode 每段 4 步。QK、SV 可分别选设备。

参考工况为 Qwen3-4B FP16、TP4、BS4、输入 128、生成 16。使用同一套 310P3 和四颗 ATLAS 的 Fast 环境。第 0 轮只用于生成计划、预热和记录，不用于筛选。时间覆盖 36 层模拟计算图，不含主机调度搜索、嵌入层、输出头、采样。以下均为模拟时延。

| 参考工况 | 冷启动 ms | 热 Prefill ms | 热 Decode ms | 热均 ms | 较 PD 时延降幅 |
|---|---:|---:|---:|---:|---:|
| PD | 294.847 | 70.721 | 51.524 | 122.245 | 0 |
| B027，开启前瞻 | 208.067 | 86.587 | 54.507 | 141.094 | −15.42% |
| B066、B074，关闭前瞻 | 632.516 | 63.819 | 75.808 | 139.626 | −14.22% |
| C35，上次 80 组的热启动并列第一 | 193.547 | 86.106 | 56.459 | 142.565 | −16.62% |
| C78，上次 80 组的冷启动第一 | 189.777 | 94.514 | 55.901 | 150.415 | −23.04% |

- 在此前 80 组原版候选的固定计划回放基础上，A 轮新增 146 组并复测 C35、C78，B 轮新增 96 组。C35、C78 和 PD 的复测计划及热启动均值已与历史记录核对。按六个参数去重后有 322 组。两轮都扩展了 Decode 摊销系数的范围，B 轮还细化了前瞻权重和 Prefill 复用系数。只报告实际扫描的候选集。
- 原版实现启用前瞻要求 h 大于 1 且 gamma 大于 0。开启前瞻的 229 组以 B027 最快，关闭前瞻的 93 组以 B066、B074 并列最快。参考工况下两者的全部分段设备及顺序相同，选择名称靠前的 B066 参加复测。两类均未在该参考工况超过 PD。
- B027 的 h、gamma、lambda、plan_hint_max、eta、amort_alpha 依次为 2、0.025、0.25、3、3、1.05。B066 依次为 2、0、0.25、3、0.05、21。B074 只将 B066 的 eta 改为 0.25。
- 复测时每种方法固定一组参数，分别为每个工况生成第 0 轮计划。每批独立评估 PD，不做逐工况选优。D16 网格包含参考工况及 39 组其他工况，另在 BS4、输入 128 下复测 D32、D64。

### 40 个输入长度与批大小组合的对照

固定生成 16 步，各候选只在 BS4、输入 128、生成 16 的参考工况选参。以下 40 个工况包含该参考点的一次复测。批大小为 1、2、4、8、16，输入长度为 16、32、64、128、256、512、1024、2048。每批一次性执行 Prefill。

| 参数 | 快于 PD | 各工况降幅的算术平均 | 每个工况各执行一次的总时延降幅 | 单点最大降幅 | 对应批大小、输入长度 |
|---|---:|---:|---:|---:|---|
| B027 开启前瞻 | 15/40 | +1.09% | +0.18% | +31.85% | 1、16 |
| B066 关闭前瞻 | 15/40 | −13.66% | +8.12% | +20.95% | 2、2048 |

B066 在输入 2048 的 5 个工况合计节省约 1740 ms，占该网格合计节省 1853 ms 的约 94%。B066 在 7 个工况有热启动权重重载。逐步回放 BS16、输入 2048、生成 16 的计划时，每个热批次 Prefill 的激活空间分配驱逐了约 28.00 GB 权重，整批权重重载约 28.03 GB。复用计划不会绕过容量约束。参考工况的 322 个候选均无热启动权重重载。

另加 BS4、输入 128 的 D32、D64 后，B027 和 B066 分别在 15/42 个工况中快于 PD。42 个工况各执行一次，B027 总时延比 PD 高 0.17%，B066 低 7.82%。逐工况等权平均的时延降幅分别为 +0.22%、−13.38%。D32 的 PD、B027、B066 热均值依次为 173.817、200.401、191.762 ms，D64 依次为 277.104、329.945、291.461 ms。两种汇总方式都不能直接代表未给定请求分布的线上收益。

### 复现固定计划搜索

在 `SB3_PPO_MultiModel/` 下用 Bash 运行。每次指定新的输出目录，按机器空闲核心数设置并行度。下方第一条搜索命令从头生成旧候选的第 0 轮计划。本次实验对旧候选沿用已经保存的原版第 0 轮计划和顺序，在同一计时内核上先复核第 0 轮的步骤耗时、通信字节，再连续执行三个热批次。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dops_sb3.bifocal_warm_search --workers 8 --candidates configs/bifocal_atlas_scan.json --out artifacts/replay_80
python -m dops_sb3.bifocal_warm_search --workers 8 --candidates configs/bifocal_warm_a.json --out artifacts/replay_a
python -m dops_sb3.bifocal_warm_search --workers 8 --candidates configs/bifocal_warm_b.json --out artifacts/replay_b
cases=(--case 4 128 64 --case 4 128 32)
for p in 128 16 2048 32 1024 64 512 256; do
    for b in 4 1 8 2 16; do cases+=(--case "$b" "$p" 16); done
done
python -m dops_sb3.bifocal_warm_search --workers 8 --candidates configs/bifocal_warm_finalists.json "${cases[@]}" --out artifacts/replay_42
python -m pytest -q tests/test_bifocal_warm.py
```

`spec.json` 记录环境、工况与候选参数，`results.jsonl` 在每个候选完成时写入一行。每个工况下的 `ranking.csv` 只按热均值排序，同分按名称显示。`*.json.gz` 保存经逐轮核对的计划以及四轮时延、权重加载量和设备缓存占用。`all.csv` 汇集全部工况，`speedup_vs_PD` 是 PD 热均值除以候选热均值，`reduction_vs_PD_pct` 为正表示候选更快。

## 2026-12-24 · Qwen3-4B 的冷启动与连续三次热启动

在 `SB3_PPO_MultiModel/` 中运行。默认测试 5 个批大小（1、2、4、8、16）、8 个输入长度（16 到 2,048 的 2 次幂）和 6 个 Decode 长度（16 到 512 的 2 次幂），共 240 个工况。输出目录需要是新目录。全量模拟会耗时数小时。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dops_sb3.bifocal_warm --case 4 128 16 --fixed-plan --save-plans --out artifacts/warm_fixed_reference
python -m dops_sb3.bifocal_warm --workers 48 --fixed-plan --out artifacts/warm_fixed_all
python -m pytest -q tests/test_bifocal_warm.py tests/test_atlas16.py tests/test_bifocal_far.py
```

- PD 和 C78 在每个工况都使用各自的空缓存开始。每轮运行同样的批大小与长度，上一轮完成后释放全部请求 KV，保留设备权重缓存、模拟时钟和调度器随机数状态。新批次从零长度 KV 开始。单批时延是该批结束时刻减去开始时刻。
- 原版 C78 使用 [固定参数](configs/bifocal_atlas_scan.json)，每个工况从 seed 0 开始。第 0 轮安排 Prefill 和每 4 步的 Decode 计划，允许 QK、SV 分开。传入 `--fixed-plan` 后，热启动逐段沿用第 0 轮的物理设备分配和执行顺序，按当前缓存重新计时。省略该选项可复现每批重排的对照实验。PD 固定 Prefill 用 NPU、Decode 用四颗 PIM。硬件、单批计算图与计时范围同下。一次性 Prefill，不做混批或分块。
- `--warm-rounds` 默认 3。可重复传入 `--case BS P D`。每个工况、每个方法各有一份 JSONL，轮次 0 是冷启动，包含逐步时延、权重加载量与各设备起止驻留字节。`--save-plans` 另存完整计划。全部完成后，`rounds.csv` 逐批列出时延及加载量，`cases.csv` 对比冷启动、每次热启动和热启动均值。降幅为 1 减 C78 时延与 PD 时延之比。
- BS4、输入 128、Decode 16 的独立逐步回放结果如下，单位为 ms。固定分配的实验使用最后一列。第 3 列单独展示每轮重新调度的结果。筛选热启动参数时只比较第 1 至 3 轮的平均时延。

| 批次 | PD | C78 每批重排 | C78 沿用冷启动计划 |
|---|---:|---:|---:|
| 冷启动 | 294.847 | 189.777 | 189.777 |
| 热启动 1 | 122.245 | 185.916 | 150.415 |
| 热启动 2 | 122.245 | 184.663 | 150.415 |
| 热启动 3 | 122.245 | 181.769 | 150.415 |
| 热启动均值 | 122.245 | 184.116 | 150.415 |

同一参考工况下，分别固定原版 80 个候选各自的第 0 轮计划和顺序。每个候选复跑三批，每批均未重载权重。C35、C36、C37 的设备分配相同，三轮均值并列最快，为 142.565 ms（Prefill 86.106 ms，Decode 56.459 ms），比 PD 慢 16.62%。冷启动最快的 C78 在固定分配热启动中排第 37。这一排名仅适用于本工况、seed 0 和本次扫描的候选集。

## 2026-12-24 · 原版 Bifocal 与 PD 在 310P3 和四颗 ATLAS 上的对比

Qwen3-4B FP16，TP4，BS4，每请求输入 128 token，随后 16 步 Decode。以同批冷启动模拟总时延排序。原版调度器使用 DOPS 的设备选择、前瞻、权重复用和摊销公式，直接执行其拓扑序和逐节点分配。此次没有执行九位表决。此前 410.048 ms 来自改过前瞻的实验，不参与本次比较。

| 方案 | Prefill ms | 首步 Decode ms | 其余 15 步 ms | 合计 ms | PD / 方案 | 较 PD 时延降幅 |
|---|---:|---:|---:|---:|---:|---:|
| PD | 128.429 | 118.113 | 48.305 | 294.847 | 1.000× | 0 |
| 原版候选集，DOPS 源码缺省 C64 | 127.274 | 30.135 | 304.338 | 461.747 | 0.639× | −56.61% |
| 原版候选集，DOPS-Serve 参考 C00 | 130.284 | 40.213 | 240.201 | 410.697 | 0.718× | −39.29% |
| 原版候选集，扫描最快 C78 | 133.766 | 3.572 | 52.439 | 189.777 | 1.554× | 35.64% |
| 固定 TP4 分片，DOPS-Serve 参考 C00 | 130.284 | 29.067 | 279.000 | 438.351 | 0.673× | −48.67% |
| 固定 TP4 分片，扫描并列最快 C35 | 133.666 | 3.216 | 48.268 | 185.151 | 1.592× | 37.20% |

**如何选用结果**

主结果采用原版候选集。硬件配置和扫描命令默认都允许 QK、SV 分开运行。表中“固定 TP4 分片”是额外对照，同时打开了分片绑定和同设备限制，不能据此推断单独绑定 QK/SV 的影响。

- 原版候选集保留原始 KV 局部性，解除上次实验附加的分片和 QK/SV 同设备限制。C78 在 Prefill 有 25/144 个层与分片组合分开执行 QK 和 SV。其 Decode 期间从 Host 加载 9,175,040 字节权重。
- 固定分片时，分片 j 可选 NPU 或 PIM j，QK、Softmax、SV 在同一设备。C35 的每层每片都在 Prefill 将 Q、K、V、O、W1、W3、W2 放在对应 PIM，QK、Softmax、SV 放在 NPU。Decode 的九类主算子全在对应 PIM，无权重重载。此结果仍按 DOPS 算子图计时。
- PD 沿用 `train.baselines` 的 `prefill_npu_decode_pim`，Prefill 主算子全在 NPU，Decode 主算子全在 PIM。首步 Decode 再次从 Host 加载 7,266,631,680 字节矩阵权重。C35 的首步节省 114.896 ms，Prefill 多用 5.237 ms，之后 15 步合计仅节省 0.037 ms。冷启动收益不能直接套到权重预驻留的服务。
- 各组使用相同的 [80 组参数](configs/bifocal_atlas_scan.json)，各有 52 组快于 PD。前 32 组粗扫，后 48 组细扫及补充缺省值。按 seed 0 选参，同值按编号取首项。C35、C36、C37、C41、C42、C43、C60、C61 并列。固定参数复测 seed 0–4，C78 平均 190.158 ms，C35 五次均为 185.151 ms。扫描最小值只适用于本次参数集合和工况。
- 本次另行独立回放全部 160 份 Bifocal 和两份 PD 计划，共 2,754 个阶段。回放总时延与原始记录最大差值为 0 ms，逐步核对容差为 1e-9 ms。

| 编号 | h | gamma | lambda | plan_hint_max | eta | amort_alpha |
|---|---:|---:|---:|---:|---:|---:|
| C64 · DOPS config.py | 3 | 0 | 0 | 3 | 0.1 | 1 |
| C00 · bifocal_reference.json | 2 | 0.5 | 0.25 | 3 | 0.1 | 1 |
| C78 | 2 | 0.05 | 0.25 | 3 | 1.25 | 0.75 |
| C35 | 2 | 0.05 | 0.25 | 3 | 3 | 1 |

### 固定参数换负载

下表均为 seed 0，各工况从空缓存开始。只更改 BS、输入长度或 Decode 步数，C78 与 C35 不重新选参。输入 512 是 DOPS 一次性 Prefill 的压力测试，超出 Het-Infer 默认每请求 128 token 的分块上限。

| BS | 输入 | Decode | PD ms | C78 ms | C78 降幅 | C35 ms | C35 降幅 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 16 | 283.493 | 177.283 | 37.46% | 167.781 | 40.82% |
| 4 | 32 | 16 | 284.646 | 178.710 | 37.22% | 169.266 | 40.53% |
| 4 | 128 | 4 | 256.200 | 147.861 | 42.29% | 146.533 | 42.81% |
| 4 | 128 | 16 | 294.847 | 189.777 | 35.64% | 185.151 | 37.20% |
| 4 | 128 | 32 | 346.418 | 245.786 | 29.05% | 236.683 | 31.68% |
| 4 | 512 | 16 | 456.437 | 385.531 | 15.53% | 367.841 | 19.41% |

### 复现

在 `SB3_PPO_MultiModel/` 中执行，输出目录须为新目录。两条命令各扫描 80 组。快速复测可分别追加 `--select C00 C64 C78` 或 `--select C35`，PD 始终一起跑。可用 `--batch`、`--prompt-length`、`--decode-length`、`--refresh-interval`、`--seed` 改工况。

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dops_sb3.bifocal_pd --workers 4 --out artifacts/atlas_original
python -m dops_sb3.bifocal_pd --workers 4 --pin-tp-shards --qk-sv-same-device --out artifacts/atlas_fixed
python -m pytest -q tests/test_atlas16.py tests/test_bifocal_far.py
```

`ranking.csv` 给出分段耗时、权重字节、加速比和降幅。`placement.csv` 展开最快方案各段的层号、分片号和九类主算子设备，step 为该段起点。每个 `*.json.gz` 包含完整计划和逐步计时。`verified.json` 保存 PD、首项和最快项的逐步独立回放结果。加速比为 PD 总时延除以方案总时延，降幅为 1 减去其倒数。

### 模拟口径

[硬件配置](configs/atlas16_tp4.json) 使用一颗 310P3（70 TFLOP/s，204 GB/s，44,278 MiB）和四颗独立 ATLAS 16ch（每颗 15.36 TFLOP/s，1,024 GB/s，8 GiB）。Switch 每端口每方向 64 GB/s，每次传输启动 2 μs，按源 TX 与目标 RX 计争用。权重从 Host 按需加载，同批各步保留缓存，沿用 DOPS 的计算与加载重叠系数。KV 按头分配在四颗 PIM，每请求按 16 token 块预留。声明 Decode 长度用于原版摊销评分，每 4 步重排。

[模型图](backend/configs/qwen_4b_shape.json) 包含 36 层，每次前向 2,088 个节点，头维 128，每片 8 个 Q 头、2 个 KV 头、2,432 个 FFN 中间通道。O 和 W2 按实际参与设备做 Ring AllReduce。DOPS fast/fast 使用峰值解析模型，未计词嵌入、LM Head、采样、额外内核启动或搜索墙钟。未执行混批、双端 KV 增量同步、ATLAS 周期仿真或实机测量。

## 2026-12-06：恢复备份原版 Bifocal

正式 `run_trial` 与参考入口已恢复 `backup/bifocal-far-focus-2026-12-03` 验证过的原版评分和调度器。默认参数为 h=2、gamma=0.5、lambda=0.25、eta=0.1、amort_alpha=1、plan_hint_max=3。网格按声明 decode 长度评分；arrival 评分预算为 4096，KV 按实际批次长度预留，刷新间隔沿用实际 decode 长度。保留旧评估的已知长度假设。

本次不修改 RL 观测、网络、奖励或训练工件。被替换的源码、配置、测试和中文注释完整保存在 `preserved/bifocal_before_original_restore_20261206/`。以下带日期的新版 far 说明为历史记录；当前正式算法以本节为准。

# 三模型 PPO（Qwen 1.8B、7B、14B）

联合训练使用分模型独立头。先在 `SB3_PPO_MultiModel/` 下运行一次 CPU 短测，检查三个模型的输出头和模型重载。

```bash
out="runs/smoke_heads_$(date +%Y%m%d_%H%M%S)"
python -m dops_sb3.train --smoke --variant A --seed 0 --n-envs 1 \
  --workloads configs/multimodel_smoke.json --model-heads --reward-baseline pd --out "$out" &&
  python -m dops_sb3.verify_run "$out"
```

正式联合训练使用 `configs/multimodel432.json`，保留 `--model-heads --reward-baseline pd` 并移除 `--smoke`。下方按实验日期保留原始参数和提交记录。

## 2026-12-04：Qwen 1.8B 参数与回填消融

本轮按用户确认在 wm2 执行：144 个单模型工况，PD 归一化，entropy 0/0.2 × 环境数 1/64，
A/B 各比较 online/历史回填与 operator/逐算子回填，加 C/D，共 24 配置 × 3 seed = 72 份。
每份从头训练 1,002,240 步（435 次更新），总 rollout 固定 2304；原有训练目录保留。

`configs/qwen18b144_factorial.json` 固定工况与预算；`dops_sb3.qwen18b_factorial prepare <新结果目录>`
生成 `matrix.csv`。索引 0–35 为单环境，36–71 为 64 环境；每个索引对应唯一参数、策略和 seed。
`slurm/qwen18b_factorial_hpc.sh` 提供 baselines、preflight、resume-check、benchmark、train、report 六个阶段；
data 节点同步、login 节点提交，Python 与测试只在计算节点运行。train/benchmark 支持退出 75 自动续排，
单环境也走一个 worker 的向量监控路径以保存未完成 episode。短测和两个单环境 C/D 耗时 benchmark
均通过后，提交 72 个独立作业，不使用任务数组或额外并发上限；实际并发由集群资源与配额决定。
训练入口为 `slurm/qwen18b_factorial_hpc.sh train <结果目录> <matrix索引>`；单环境申请 1 CPU，64 环境申请 64 CPU。

回填通过 `--reward-assignment online|operator` 切换，恢复时禁止改模式或奖励分母。
原始 `train/loss` 保留最后 minibatch 口径；汇总按更新编号计算分项加权平均 loss，并保留全部 seed。
性能沿用固定 batch 的 decode 计时：TTFT 为第一轮 decode 完成，TPOT 为剩余 decode 的平均间隔，
同时导出 prefill 完成、E2E 与输出吞吐。两种回填不改变同轨迹总奖励，历史中文注释保留。
本轮 `--final-only` 保留周期 checkpoint，只在训练结束后回放 Final 并原生重载验证。
测速单独使用 128 步和六种输出长度的评估样本，报告实测时间与正式预算的外推值，不计入正式结果。

方案见 [精简实验方案](reports/2026-12-04_Qwen1.8B参数与回填消融方案.md)。

本目录独立于现有 `../SB3_PPO/`。旧目录中的代码、checkpoint、训练日志和报告原地保留；新代码和新结果全部写在 `SB3_PPO_MultiModel/`，不能把本目录同步到旧 HPC 工作目录。

本轮只使用 DOPS fast/fast 解析模拟，不运行真实 LLM 生成，不代表 NPU/PIM 真机性能。模型名称沿用项目 shape 文件。

## 2026-12-05：模型专属输出头实验

本分支的新增入口为 `--model-heads --reward-baseline pd`。仅训练多输出头方法，不安排 one-hot 共享头对照、不做到达负载泛化、不设置性能通过门槛。原有默认策略入口保留，以便已有工件和回归测试继续读取。

- Actor、Critic 各自两层 64 单元、Tanh，彼此不共享参数；各主体跨三个 LLM 共享。
- 仅末端 Linear 分为三套，顺序固定为 `1.8b / 7b / 14b`。A/B 每个动作头输出2个 categorical logits，C/D 输出9个 Bernoulli logits；每个价值头输出1个标量。
- 删除策略输入中的五个模型结构特征；不加入模型 one-hot。完整 observation 末尾保留模型 ID `0/1/2` 随 rollout 保存，但在进入 MLP 前剥离。A/B/C/D 的主体输入为18/26/9/18维，完整 observation 为19/27/10/19维。
- A/C 三个设备时间线和全部奖励都除以当前模型、当前工况的 PD 总耗时。阶段与算子标志、KV、驻留比例、动作前缀和工况编码保持原定义。`speedup` 仍是全 NPU 耗时除以策略耗时。
- `normalization.json` 明确记录 `timeline_baseline=pd` 与 `timeline_C_by_workload_s`；旧 `C_by_workload_s` 保留全 NPU 参考，`reward_C_by_workload_s` 保存 PD 参考。
- 训练、动作评估、价值 bootstrap、并行评估、原生重载都逐样本选头。各头独立随机初始化，按原 PPO minibatch 平均损失更新，不另做每头等权损失。
- A/B/C/D 各 seed 0、1、2，64个环境、每环境36步，每份1,002,240环境步；合计12,026,880步。学习率3e-4、entropy=.2、γ=1、GAE λ=.95、batch64、10 epochs；A/B按算子分配奖励，C/D按段。
- 432个训练工况全部评估，保存 Initial、15次周期记录和 Final；最终不筛 seed。每份保留动作、原生日志、checkpoint、训练曲线，汇总由 `dops_sb3.model_head_report` 输出。

wm2 工作目录为 `/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_MultiHead`。依赖复用 `.hpc-venv`，实验输出为 `runs/qwen_three_models_multihead_pd_20261205_64cpu`。代码经 data 节点同步并逐文件比较后，在 login 提交计算节点预检：

```bash
sbatch -A hpc2006191081 -q high -p C064M0256G -N1 -n1 -c16 --mem=64G -t00:30:00 \
  -J modelhead-check -o runs/qwen_three_models_multihead_pd_20261205_64cpu/logs/preflight_%j.out \
  slurm/multihead_hpc.sh preflight runs/qwen_three_models_multihead_pd_20261205_64cpu
# 同口径432项基线已就位后提交；训练通过 afterok 等待计算节点预检成功：
bash slurm/submit_multihead_hpc.sh runs/qwen_three_models_multihead_pd_20261205_64cpu <预检作业号>
```

预检在较小CPU资源块上完成2/64环境的正确性与恢复测试；正式训练每项64 CPU。提交脚本创建0–11数组，索引按 `A0,A1,A2,B0,…,D2` 排列，依赖预检成功后才启动。单次时限5天，提前6小时在完整 PPO 更新边界保存状态并自动重排；汇总作业等待全部12项成功结束。SSH断开不影响 Slurm 作业。

当前执行与验收记录见 `reports/2026-12-05_多输出头wm2训练/README.md`。以下历史章节保留各自当时的输入、奖励与实验范围。

本次修改、旧版保留和验证记录见[实现与验收](reports/2026-11-23_三模型实现与验收/README.md)。

正式训练已按博雅A/B、wm2 C/D分工提交；作业号和启动状态见[双集群训练记录](reports/2026-11-23_三模型双集群训练/README.md)。

## 2026-12-02：Bifocal 公开预算 far 修正

decode 的未来访问次数改为 `max(0, reserved_decode_tokens - t - 1)`，`t` 从 0 开始。刷新 stride 只决定何时重新搜索，不再截断迁移收益。当前 token 已由 EFT 计费；预算末尾不添加 stride 下限。

默认 A+B 路径只建一张下一 token 成本表，以访问次数相乘；命中仍按每个候选计划的权重工作集与当前容量判断。decode far 减去同一节点可行设备中的最小值，κ 保持 1。prefill 的次数 1、预测落点 k*、near 和一致性惩罚保持原逻辑。`shadow_replay=false`，迁移限额未启用；显式打开 shadow 时仍会逐次模拟访问。

固定网格的 decode 长度是事先声明的定长预算。`run_trial(..., reserved_decode_tokens=B)` / `--reserved-decode-tokens B` 支持预算内提前停止；调度评分不读取实际 EOS。到达场景经用户确认统一声明 B=4096，Bifocal 的刷新间隔也按 B 计算。PD 与 Bifocal 使用相同的 KV 预留；旧 PD 曲线的预算不同，不能直接复用。新到达输出在 `selection.json` 记录预算，禁止直接续写缺少该字段的历史目录。

先验收 9 个单点与 3 个到达场景，通过后再考虑全量 432+174。代码、回归测试、隔离的 HPC 同步和小规模验收记录见[本次修复记录](reports/2026-12-02_Bifocal_public_budget/README.md)。下方 11 月 30 日记录保留当时的 stride 版本语义。

## 2026-11-30：Bifocal 刷新节拍修复与参考回放

多模型、arrival、BurstGPT 和 preflight 调用侧显式传入 `refresh_interval=refresh_stride(decode_length, cap)`。`run_trial` 与 `prepare_far_focus` 只接收外生 stride；cap 仅校验上限，超限报错，不裁剪或派生 stride。训练网格保持 `min(256, ceil(decode_len/16))`，每工况共 17 次刷新，A/B/C 的评分语义不变。

`configs/bifocal_reference.json` 固定 `h=2, gamma=0.5, lambda=0.25, plan_hint_max=3, eta=0, far_mode=both, kappa=1, shadow_replay=false`。新参考回放不搜索参数，不训练或选择 PPO，每个结果均独立逐 token 验证。`legacy` 映射为 `decode-only`、`prefill` 映射为 `both`；旧 `eta/amort_alpha` 已停用，旧窗口不再决定评分次数。因此新 `both` 与历史 frozen 算法不同，不能覆盖旧结果。

博雅先在新实验目录写入 `bifocal_params.json` 和实验说明，完成源码逐文件内容核对后提交：

```bash
bash slurm/submit_multimodel_boya.sh <实验目录> reference-smoke
# smoke COMPLETED/0:0 且日志、独立回放正常后：
bash slurm/submit_multimodel_boya.sh <实验目录> reference
bash slurm/submit_arrival_generalization_boya.sh <实验目录> <新泛化目录> reference <冻结泛化目录>
```

正式网格为三模型合计 432 工况（每模型 144），4 个分片。泛化复用 `configs/arrival_generalization.json` 对应的冻结请求、校准、PD 曲线和每模型 58 场景，只重算 Bifocal；准备与汇总都在计算节点执行。上述新分支保留 `node003` 排除，泛化还保留 `hgx002` 排除。修复、验证、同步和提交证据见[第二阶段报告](reports/2026-11-30_Bifocal_stride_boya/README.md)。

## 2026-11-29：PD 奖励归一化对照

新训练使用 `--reward-baseline pd`，逐步奖励为 `−Δtime/T_PD`，A/B 的算子奖励也用相同 PD 分母，完整 episode 奖励为 `−T/T_PD`。PD 是当前模型、当前工况、相同硬件下的冷启动 Prefill-NPU / Decode-PIM 完整耗时，复用已验收的432项固定基线。

本轮只从头重训 A/B，各 seed 0、1、2，每份仍为1,002,240环境步。网络、输入、动作、采样、学习率、entropy=.2 和评估频率保持原设置。A/C 的时间线输入仍除以全NPU耗时；奖励缩放独立保存。`normalization.json` 的 `C_by_workload_s` 是输入尺度，`reward_C_by_workload_s` 是奖励尺度；`speedup` 继续表示全NPU相对加速比。周期 Best 和 Final 的选 seed 指标随 reward 改为逐工况 `T/T_PD` 等权均值，报告同时保留三个模型各自的结果。

默认 `--reward-baseline all_npu` 保持旧行为。旧 A/B 工件和仍在训练的 C/D 不变；续训、checkpoint恢复和时限重排禁止切换奖励目标。新旧奖励不能混在同一次 A–D 选模中。若最终采用PD目标进行四组消融，C/D也需另行从头重训。

新实验使用独立博雅源码目录 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_PD_MultiModel` 和 `runs/qwen_three_models_pd_20261129_64cpu/`，原目录不覆盖。Slurm入口第三个参数为奖励分母，例如 `bash slurm/multimodel_boya.sh train <新实验目录> pd`；不传时仍为all-NPU。验证和提交记录见[PD重训记录](reports/2026-11-29_PD归一化重训/README.md)。

## 保留的单模型版本

- 当前完整单模型工作目录：`../SB3_PPO/`，包括已有 `runs/` 和 `reports/`。
- 修改前源码快照：`preserved/SB3_PPO_single_model_source_20261123.tar.gz`，涵盖 dops_sb3、backend、configs、tests、slurm、requirements 和 README。
- 旧训练结果清单：`preserved/single_model_results_inventory.json`，记录 48,828 个文件的路径、大小和修改时间。源码按实际文件内容保存，包含尚未提交的改动。
- 原 README 另存为 `README.single_model_20261123.md`，只用于历史查阅。
- 新训练、基线、Bifocal 和绘图入口拒绝把输出写进旧单模型目录；新训练输出目录必须不存在，只有本轮自身的断点恢复可复用目录。

## 实验设置

| 项目 | 设置 |
| --- | --- |
| LLM | 本地 Qwen 1.8B、7B、14B shape；每个 episode 只处理一种模型 |
| 硬件 | 固定 1 NPU + 2 PIM、FP16、TP_QKV=TP_FFN=2 |
| 负载 | 输入和输出长度各取 64、256、512、1024、2048、4096；batch 取 1、4、8、16 |
| 数量 | 每模型 144 个，共 432 个；共同满足输入长度＋输出长度≤8192 |
| 采样 | 每次 reset 在 432 项中均匀抽取；每模型 144 项，因此模型等权 |
| 冷启动 | 每个批次重新建立对应模型的 KV、权重缓存与设备/链路时钟 |
| 奖励 | `−Δtime / 当前模型当前工况的冷启动全 NPU 耗时` |
| 决策 | 九类主算子跨全部层共享；段内复用放置，逐真实 token 推进模拟器 |
| 刷新 | `min(256, ceil(decode_len/16))`；共同网格每批共17段 |
| 训练 | A/B/C/D 各 seed 0、1、2，从头初始化，共12份共享策略 |
| 每份预算 | 1,002,240 环境步＝435 rollouts；三个 LLM 共同使用 |
| 总预算 | 12,026,880 环境步，不包含 Bifocal 和基线评估 |
| PPO | 64环境×36步；mini-batch64、10 epochs、lr=3e−4、γ=1、GAE λ=.95、entropy=.2；Actor/Critic 各64×64 |
| 周期评估 | 每66,816环境步一次，共15次；Final在最后一次更新后另外评估 |

四组都追加五维模型输入，顺序为层数、hidden、FFN、Q heads、KV heads，统一取 `log1p`。模型配置随训练工件保存为 `model_shapes.json`。

| 组别 | 新输入维度 | 动作 | 每批环境步 |
| --- | ---: | --- | ---: |
| A | 23 | Discrete(2)，逐类算子 | 153 |
| B | 31 | Discrete(2)，逐类算子 | 153 |
| C | 14 | MultiBinary(9)，整段放置 | 17 |
| D | 23 | MultiBinary(9)，整段放置 | 17 |

B/D 保留各类权重在 NPU/PIM 的驻留比例。相同环境步数下 C/D 经历的完整推理批次数约为 A/B 的九倍；报告同时列出实际批次数和请求数。保留这一预算差异，不将其表述为等请求量对照。

配置入口为 `configs/multimodel432.json`，小预算集成测试使用 `configs/multimodel_smoke.json`。主实验不要求单模型专用 RL，不设性能通过阈值。三个 LLM 均参与训练，本轮不据此声称未见模型泛化。

## Bifocal 与 PD

`configs/bifocal_multimodel64.json` 固定64候选，原16组完整保留，新增48组。新增组使用 `both` 模式，扩展 h、gamma、lambda 和 prefill/decode 远期评分窗口。固定 eta=amort_alpha=0、plan_hint_max=3；gamma=0时不重复搜索不同h。扩展范围和生成种子20261123记录在 `configs/bifocal_search_space.json`。

每个候选评估全部432项，共27,648项；逐工况除以对应全NPU耗时后等权平均，选出一套跨模型共用参数。远期评分窗口不改变执行刷新间隔，也不读取真实剩余输出长度。候选结果逐项原子落盘，重跑相同搜索时跳过已经完成的项目；参数、模型、基线、工况或分片数改变时禁止复用旧搜索目录。

选中参数在432项上重新生成计划，并独立逐token回放。最终比较A/B/C/D各seed、共用参数Bifocal和PD的耗时；主指标不包含策略或调度器的CPU决策开销。Bifocal实际搜索墙钟另存。

## 本地验证

可以使用原目录已有依赖环境，但从本目录启动，Python 导入本目录的 `dops_sb3`：

```bash
../SB3_PPO/.venv/bin/python -m pytest tests/test_multimodel.py tests/test_multimodel_report.py tests/test_multimodel_training.py -q
PYTHONHASHSEED=0 ../SB3_PPO/.venv/bin/python -m dops_sb3.preflight_multimodel runs/new_preflight
PYTHONHASHSEED=0 ../SB3_PPO/.venv/bin/python -m dops_sb3.train --smoke --variant C --workloads configs/multimodel_smoke.json --out runs/new_smoke_C
../SB3_PPO/.venv/bin/python -m dops_sb3.verify_run runs/new_smoke_C
```

容量短测预留最大工况的完整KV，并执行prefill与首个decode token；它不代表完整4096-token回放或正式训练已经完成。所有短测结果单独存放，不能混入正式比较。

## 双集群独立目录

新代码只同步到 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_MultiModel`。保留旧 `/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO`；可以复用旧 `.boya-venv` 依赖环境，不修改该环境。

博雅在 headnode01 完成传输、逐文件内容核对和 Slurm 提交；继续排除 node003。北大 wm2 的新目录为 `/lustre/home/2501111916/workspace/DOPSRT_SB3_PPO_MultiModel`，经 data 节点上传与核对、login 节点提交，复用旧目录的 `.hpc-venv`。所有测试与计算都在 Slurm 计算节点运行。

每份作业申请64 CPU；训练仍为64环境×36步，每份策略的预算不变。当前分工如下：

| 集群 | 工作 | 并发上限 |
| --- | --- | ---: |
| 博雅 | A/B，各三个 seed，数组索引0–5 | 2份训练 |
| wm2 | C/D，各三个 seed，数组索引6–11 | 6份训练 |
| wm2 | Bifocal四个分片，与训练并行 | 4个分片 |

实际并发由排队和配额决定。博雅固定基线完成后，将同一个 `baselines.json` 经 wm2 data 节点复制并逐字节核对；两个集群不分别生成不同归一化基线。

博雅已通过预检后，提交A/B时给出正在运行的基线作业号：

```bash
module load slurm
cd /ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_MultiModel
bash slurm/submit_multimodel_boya.sh runs/qwen_three_models_20261123_64cpu 184563
```

wm2 先提交 `slurm/multimodel_hpc.sh preflight <实验目录>`。预检完成且共同基线复制完成后，在 login 节点运行 `bash slurm/submit_multimodel_hpc.sh <实验目录> <wm2预检作业号>`。入口从sacct确认预检成功，再启动C/D及Bifocal；选参回放依赖Bifocal完成。已完成预检无需仍保留在Slurm控制器的实时作业表中。

PPO临近时限时保留优化器、随机状态和未完成批次后重排。Bifocal若因时限退出，可用相同参数重跑对应分片，复用已完成项目。最终报告需待博雅A/B与wm2的C/D及Bifocal工件汇合后单独提交，不设置跨集群Slurm依赖。

可以只提交 `slurm/multimodel_boya.sh preflight <新目录>` 做计算节点验收。写代码和短测不等于已提交正式十二份策略训练。

## 工件

每个实验根目录包含：

- `A/seed0` 等十二个目录：Initial/Best/Final、checkpoint、原生日志、逐模型和逐工况评估、完整配置。
- `baselines.json`：各模型各工况的全NPU、全PIM、PD基线。
- `bifocal/`：搜索结果、完整候选排名、共用参数、选中计划和回放结果。
- `comparison/per_workload.csv`：每模型、工况、方法及seed的毫秒耗时、全NPU归一化值、相对PD/Bifocal比值。
- `comparison/by_model.csv`：逐模型及总体均值、seed标准差；`training_budget.csv`：实际训练量。
- `comparison/selected_model/`：按共同训练工况Final均值选出的共享策略、模型结构与归一化配置。

最终汇总入口：`python -m dops_sb3.multimodel_report <实验根目录>`。必须等十二份正式模型和Bifocal选参回放都完成后运行。

## 训练结束后的到达负载泛化

最终测试同时保留一组**训练范围内对照**：原432个训练工况全部纳入，每个LLM 144项，
与下面174个新到达场景分开统计。对照沿用已经冻结的各策略seed，复用同一seed训练前Initial和
训练后Final的确定性评估与实际分配动作；比较Initial、PD、Bifocal、全NPU、全PIM，
并保留其他seed的逐工况结果、算子PIM比例及动作变化，帮助区分训练内改善与新负载泛化。
这些工况也用于选模，不能算独立留出测试；动作变化本身也不证明分配最优。

`prepare`在冻结后自动生成`training_control/README.md`、`per_workload.csv`、`by_model.csv`、
`operator_placement.csv`、`placements.json`和`summary.json`，最终报告链接到这组对照。
它复用已有评估记录，不重新回放或训练；不与到达排队、TTFT、TPOT指标混为一项总分。
已完成的A/B到达实验可在计算节点单独补充，原指标、曲线、模型及请求保持不变：

```bash
python -m dops_sb3.training_control runs/qwen_three_models_20261123_64cpu_arrival_generalization_AB
```

对照目录已存在时拒绝覆盖。新提交的到达测试继续排除`node003`和目录读取异常的`hgx002`。

按照研究目录调研 PDF 第15页的前三项，新增 **Azure 真实轨迹、Poisson 到达、Gamma 突发到达**，同时保留 BurstGPT。第三项先实现 Gamma；本次不加入 MMPP。入口为 `dops_sb3/arrival_generalization.py`，参数固定在 `configs/arrival_generalization.json`。

| 负载 | 长度与到达时间 | 每个 LLM 的场景数 |
| --- | --- | ---: |
| Azure 2024 Code | 原始长度配对；原速一次，按参考负载缩放七次 | 8 |
| Poisson | Azure 同一组长度配对；指数到达间隔，七个 λ | 7 |
| Gamma | Azure 同一组长度配对；七个 λ × 五个 CV | 35 |
| BurstGPT | 独立新片段；原速一次，按参考负载缩放七次 | 8 |

三种 LLM 合计 **174 场景**，每场景比较 A/B/C/D、Bifocal、PD、全 NPU、全 PIM，共 **1,392 行方法结果**。同一方法的策略权重跨三个 LLM 共用；每次只回放一个 LLM。

- 每个真实源按时间顺序分9层，第一层抽128条独立校准请求，另8层各抽128条测试请求；固定随机种子20261124。每源1,024条测试请求，没有把缩放后的重复回放计作新请求。BurstGPT 排除旧测试用过的行。
- 保留输入/输出长度配对和原时间差；剔除非正长度、任一长度超过4096或总上下文超过8192的记录，不截断长度。保存原行号、时间戳、筛选计数。Azure 保留微秒；BurstGPT 的整数秒精度不能通过缩放恢复。
- 每个源、每个 LLM 独立计算 `C_ref = 1 / 校准请求的平均冷启动 PD(batch=1)服务时间`。它是负载归一化参考，不是测得的最大可持续 QPS。λ 取 `[0.25,0.5,0.7,0.8,0.9,1,1.1] × C_ref`，所有方法使用同一 λ。
- Gamma 的 CV 为 `[0.5,1,2,4,8]`，`shape=1/CV²`、`scale=CV²/λ`；CV=1 与 Poisson 使用同一序列。实际样本均值和 CV 一并报告，不把目标参数当成实测值。
- 真实轨迹按 `t'=(t−t0)/s` 缩放，各片段使用同一倍率；报告原速/新速的平均与峰值 RPS、到达间隔和长度 P50/P95/P99。每段从空队列开始，片段之间不连续。

采用开环到达：预先生成全部请求，服务拥塞不会推迟后续到达。固定1秒半开时间窗、窗末就绪、batch≤16、FIFO串行服务；同一场景的所有方法共享请求与批次。每批冷启动、按最大输入和输出长度补齐，短请求按 token 前缀曲线完成。策略只做算子放置，不感知队列；结果属于模拟服务，不能表述成真机连续组批系统的验证。

输出 TTFT、E2E、TPOT、组批等待、设备排队及其分位数、含空闲和排空时间的吞吐、相对 PD 的总服务耗时降幅。单 token 请求不计入 TPOT 分位数。默认 `slo=null`，不另设性能通过阈值；需要 SLO goodput 时在冻结前填 `{"ttft_s": ..., "tpot_s": ...}`。1,024条请求中的 P99 尾部样本有限，应结合8个片段结果解读。

### 节点故障后的 checkpoint 恢复

正常时限续训仍使用 `resume_next` 中的完整模型、采样器及 RNG 状态。若节点故障前没有完整快照，
可用 `dops_sb3.train --recover-checkpoint <旧目录/checkpoints/ppo_N_steps.zip> --out <新目录>`
恢复权重和优化器；原目录保留，采样器重新初始化，不能表述为逐步一致的恢复。
当前恢复入口适用于各环境 episode 等长的同步工况，本轮 C/D 均为17步。
周期 checkpoint 在 PPO 更新前保存，因此按已完成的 `n_updates / n_epochs` 回退累计步数，
丢弃尚未更新的 rollout，裁齐新目录中的日志及评估历史，再训练到原定累计预算。
`recovery.json` 与 `continuation.json` 记录恢复来源、实际起点及采样重置。

wm2 使用 `slurm/multimodel_hpc.sh recover <实验根目录> <新输出目录> <旧checkpoint>`；
先在同一计算作业内运行恢复回归，再训练及原生重载验收。单份恢复仍使用相应数组索引和64 CPU。
提交后在 `submission_hpc.csv` 追加 `train_C_seed0,<新数组号_6>`、`path_C_seed0,<相对新目录>`，
并在本地 `launch.json` 的 `wm2.training_replacements["C/seed0"]` 写相同 `job_id`、`path`。
完成检查核对两份记录并等待替代作业验收；传输时将新目录映射到博雅的标准 `C/seed0`，
连同恢复说明一起收集，不改写 wm2 原失败目录，也不跳过该 seed。

### 完成检查与集群流程

1. 本地协调器读取两边实际提交记录和 Slurm accounting。只有 A/B/C/D 全部12份训练（含脚本末尾的原生重载验证）与 Bifocal 选参回放均为 `COMPLETED/0:0`，才允许继续。
2. 经 wm2 **data** 读取 C/D 和 Bifocal 工件，在博雅新目录安装并逐文件读回比较；不覆盖内容不同的既有工件。保留首次 `training_completion.json`。
3. 博雅计算节点再次核对12份训练预算、模型结构、硬件、432工况与回放标记。按训练网格 Final 均值为 A/B/C/D 各选一个 seed，固定 Bifocal 已选参数；冻结完成后才读取测试样本，测试结果不参与选模或调参。
4. Slurm 顺序执行 `prepare → calibrate → build → all_npu → profile数组 → report`。每个重型任务64 CPU，profile最多两份并行；继续排除node003。全NPU先生成每个新形状的精确归一化耗时，随后加载冻结策略。Bifocal 对新形状生成计划并独立逐token回放。

本地只读检查：

```bash
../SB3_PPO/.venv/bin/python slurm/post_training_generalization.py qwen_three_models_20261123_64cpu \
  --login-socket /private/tmp/dopsrt-wm2-login-20261124-1405.sock
```

完成后，在同一命令添加 `--launch --data-socket <本次已认证的wm2-data控制socket>`。未完成时仍只检查；需要验证码时先请用户完成新认证，不能复用旧验证码。既有3小时巡检在完成检查通过后执行此入口。六个提交阶段记录在 `arrival_generalization_jobs.csv`，重复调用不会重复提交；全部阶段已提交后只查询博雅新作业，无需继续连接wm2。

新输出固定为博雅 `runs/qwen_three_models_20261123_64cpu_arrival_generalization/`，与训练、旧单模型和旧 BurstGPT 结果隔离。`profiles/<method>/` 逐形状原子保存曲线，明确失败后可针对失败阶段复用已完成曲线；不会自动重新训练。测试结果在 `report/metrics.csv`、`report/window_metrics.csv` 和 `results/<case>/<method>/`；请求清单、冻结模型、校准参考和Bifocal计划都保留。

用户已于2026-11-27授权先测试完成的A/B。协调器增加 `--variants AB`，只要求A/B六份训练及Bifocal选参回放完成；选seed规则、三个LLM、到达分布和基线均沿用上述合同。此模式不收集C/D模型，不生成需要全部策略的训练汇总。

```bash
../SB3_PPO/.venv/bin/python slurm/post_training_generalization.py qwen_three_models_20261123_64cpu \
  --variants AB --launch \
  --login-socket /private/tmp/dopsrt-wm2-login-20261125-resume.sock \
  --data-socket /private/tmp/dopsrt-wm2-data-20261127-recovery.sock
```

A/B完成证据和作业记录分别为训练目录中的 `training_completion_AB.json`、`arrival_generalization_AB_jobs.csv`，输出为 `runs/qwen_three_models_20261123_64cpu_arrival_generalization_AB/`。本轮比较all-NPU、all-PIM、PD、Bifocal、A、B六种方法；profile数组为0–4、最多两份并行。默认不带 `--variants AB` 的全量流程仍等待12份训练，使用原独立路径；以后沿用相同种子和配置生成的请求可配对比较，不按A/B测试结果重新选模或改参。

数据由 `slurm/download_arrival_data.sh` 在 headnode01 下载官方 [Azure 2024 Code 发布文件](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024)，大小691,989,454字节；[字段与许可证说明](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)。CC-BY，引用 Stojkovic et al., *DynamoLLM*, HPCA 2025。BurstGPT 复制原始 CSV 到新的 `data/`，不修改原数据。代码和结果不写入旧 `SB3_PPO`。
