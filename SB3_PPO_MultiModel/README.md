# Fast 训练与回放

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

[Mistral Large 2 2407](https://docs.mistral.ai/models/model-cards/mistral-large-2-0-24-07) 采用 [123B 稠密结构](https://huggingface.co/second-state/Mistral-Large-Instruct-2407-GGUF/blob/main/config.json)，88 层按每段 22 层划分。405B 按 32、32、32、30 层划分，段内 NPU TP2、PIM TP4。每个 NPU 可见 128 GiB，每个 PIM 可见 64 GiB。容量仅在调度与内存管理中扩大，算子模拟器的时钟与带宽保持不变，不模拟额外访存层级。输入嵌入在首段预留容量，不计查表时间。先逐段校验容量上界，再按同编号分片的四段合计值统计占用。单批依次通过四段，跨段仅传残差，不模拟多批流水并发。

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
python -m dops_sb3.train --smoke --hardware system2_lut32 --variant C8 \
  --model-heads --reward-baseline pd --n-envs 1 --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo"
```

短测省略 `--workloads` 时，每个模型各用 BS 4、输入 128、输出 16，执行两个 rollout。每条短轨迹执行 16 次 forward，PPO 决策 16 次。验收检查参数更新、有限损失、日志和重载回放，结果写入 `verification.json`。

## 生成基线、训练和导出

沿用上面的环境变量。下面是 System 2 的 C8 配置，每轮 64 个环境各采 36 次决策。切换到 System 1 时将 `hw` 设为 `system1_lut32` 并重新生成基线。

```bash
hw=system2_lut32
spec=configs/fast_qwen3_288.json
# 扩展版同时改为 hw=system2_scale 和 spec=configs/fast_scale_288.json
out=$(mktemp -d "runs/${hw}_c8.XXXXXX")
python -m dops_sb3.fixed_baselines "$spec" "$out/fixed.json" --workers 64 --hardware "$hw" &&
python -m dops_sb3.train --hardware "$hw" --workloads "$spec" --fixed-baselines "$out/fixed.json" \
  --variant C8 --hidden-size 64 --seed 0 --sampling cost --n-envs 64 --model-heads --reward-baseline pd \
  --ent-coef 0 --total-timesteps 1002240 --final-only --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo" --workers 64 &&
python -m dops_sb3.serving.export_hetinfer "$out/ppo"
```

- 训练与周期评估覆盖同一张网格。按输出长度分组时，每组只有 48 项，无法在组内无重复地选取 64 项。
- 两档均用 `--sampling cost --n-envs 64`。每个模型按 `B × (D − 1) × (P + D/2)` 估计纯 Decode 累计 KV 访问量，均分四档。每档有两个模型各 36 项，每批各取 32 项。排序不参与奖励。
- 需要独立随机采样时可显式指定 `--sampling random`，不在同一实验目录切换采样或硬件。
- [ServingEnv.step](dops_sb3/serving/env.py) 每个决策段接收一组九位动作。连续含有 Prefill 的批次共用一次决策，包括分块和混合批次。进入纯 Decode 后立即决策，之后每 `min(256, ceil(D / 16))` 个成功的纯 Decode forward 再决策。D 取段首参与 Decode 的请求中最大的目标输出长度。遇到新 Prefill 时提前结束当前 Decode 段。
- 每次 forward 仍独立选批、处理内存和计时。容量回退只缩批重试，沿用当前动作。PPO 奖励为本段累计耗时除以整批 PD 耗时后取负。忙率按上一整个决策段累计设备计算时间，先在同侧 rank 之间取平均，再除以该段时长。
- 同步工况的首个输出来自最后一个 Prefill 分块。BS 8、输入 512、输出 64 的 72 次 forward 分为 17 段，首段 9 次，随后 15 段各 4 次，末段 3 次。训练日志的 `l` 等于 `prefill_decisions + decode_decisions`，`forwards` 单列。旧版逐次决策的训练日志和采样快照应使用原版环境读取。
- 正式训练预算单位为决策。同样的步数将执行更多 forward。Het-Infer 仿真入口用 `--checkpoint` 和对应的 `--state C8` 或 `--state C10`，自动预热两侧并回放同一条 PD 参考轨迹，按相同的决策段调用单头策略。
- PD 在 NPU 执行 Prefill、PIM 执行 Decode。单条轨迹总奖励为 `−T策略 / T_PD`，加速比为 `T_PD / T策略`。全 NPU、全 PIM 和 PD 共用同一组工况与硬件。
- `--final-only` 保留周期评估和检查点。训练结束后只重放 Final。查看 `summary.json` 中的 `final`，导出的分模型策略位于 `hetinfer/last_model/`。

## C8 和 C10 的对照

两个变体共用同一组热启动 PD 基线。将上面的 `--variant C8` 换成 `--variant C10`，使用新的输出目录。实验的 `experiment.json` 会记录输入顺序。模型编号只用于训练时选头，导出单头后直接输入下表的 8 维或 10 维。

| 位置 | 字段 | 定义 |
| --- | --- | --- |
| 1 | 累计时延 | 从首条请求到达算起的累计时间除以该工况完整的 PD 时延 |
| 2–3 | 设备忙率 | 上一决策段 NPU、PIM 的平均忙率，首段为零 |
| 4 | KV 长度 | 已到达且未完成的请求的平均历史长度，取 log1p |
| 5–7 | 请求规模 | 完整输入长度、目标输出长度和活跃请求数，分别取 log1p。异长批次用活跃请求的最大输入和最大目标输出 |
| 8 | 阶段 | 纯 Decode 为 1，含 Prefill 为 0 |
| 9–10 | 仅 C10 | 已释放临时工作区后，分别计算 NPU、PIM 的已用容量比例。多段时按各段合计字节计算 |

C22 保留为相同 8 维加两侧 7 类权重驻留率。旧版不同输入宽度的模型继续使用原实验源码。System 2 的仿真入口已对齐分段、状态构造和整条轨迹的 PD 分母。

博雅一号使用独立实验目录中的 `source/slurm/fast_state_boya.sh`。脚本默认 `HARDWARE=system2_lut32`、`SAMPLING=cost`、`N_ENVS=64`。扩展版设置 `HARDWARE=system2_scale`。在计算节点生成对应的 `fixed_${HARDWARE}.json`，与 `source/`、`logs/`、`runs/` 同级。按变体、采样方式和种子区分结果。

## 独立回放 Bifocal

[Bifocal](dops_sb3/serving/run_bifocal.py) 在完整计算图上逐节点打分，不经过 PPO 动作接口。每个模型覆盖 4 个 BS，输入与输出长度分别取 128、512、1024、2048、4096。对齐版和扩展版各两个模型，各 200 组。输入表只复用训练配置的调度设置。比较时使用同一分片执行器的 `--pd`。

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

扩展版使用 `--system 2 --model 123b` 或 `--system 2 --model 405b`，分别读取 `system2_scale_123b` 和 `system2_scale_405b` 参数。当前批量核要求 `lambda=eta=0` 且 `h` 为 1 至 6。全程调用 Python 原版打分时，用 `--original "$r/params.json"` 替换 `--params "$r/params.json" --check 0 1`。修改硬件或调度设置后需重新生成输入表。
