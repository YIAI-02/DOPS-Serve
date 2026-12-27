# Fast 训练与回放

以下命令在 `SB3_PPO_MultiModel/` 目录执行。使用 Linux、Python 3.12 和 CPU 版 PyTorch。原生 Bifocal 和对应测试还需要 GCC。

## 选择配置

| 文件 | 用途 |
| --- | --- |
| [system1_lut32.json](configs/system1_lut32.json) | `--hardware system1_lut32`，一块 310P3 共享四个分片，MPW 共四个 PIM rank |
| [system2_lut32.json](configs/system2_lut32.json) | `--hardware system2_lut32`，四块 PyTorchSim NPU 和四块 ATLAS PIM，两侧均为 TP4 |
| [fast_qwen3_432.json](configs/fast_qwen3_432.json) | Qwen3-4B、8B、14B 的 432 组训练与周期评估工况，无单独留出集 |
| [ppo.json](configs/ppo.json) | PPO 超参数。实际步数由工况文件和命令行确定，最终参数保存在运行目录的 `ppo_config.json` |

每个模型覆盖 BS 1、4、8、16，输入和输出长度分别取 64、256、512、1024、2048、4096。调度器每批最多接纳 16 个请求，每次 forward 的 token 预算为 512，Prefill 分块为 128。热启动预热两侧权重，KV 从空开始。预热时间单列，运行期间的权重重载照常计时。

System 2 每块 NPU 为 240 GB/s、16 GiB，每块 PIM 为 512 MAC/周期、512 GB/s、8 GiB。两套系统都用 128 GB/s、1 µs 互连。Fast 使用算子查表和 Roofline 估计时间，输出为模拟结果。

## 环境与短测

已有项目虚拟环境时直接激活。新环境在激活后执行 `python -m pip install -r requirements.txt`。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="$PWD/.mpl-cache"
mkdir -p runs
python -m pytest -q

out=$(mktemp -d runs/smoke.XXXXXX)
python -m dops_sb3.train --smoke --hardware system2_lut32 --variant C8 \
  --model-heads --reward-baseline pd --n-envs 1 --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo"
```

短测省略 `--workloads` 时，每个模型各用 BS 4、输入 128、输出 16，执行两个 rollout。每条短轨迹执行 16 次 forward，PPO 决策 2 次。验收检查参数更新、有限损失、日志和重载回放，结果写入 `verification.json`。

## 生成基线、训练和导出

沿用上面的环境变量。下面是 System 2 的 C8 配置，每轮 64 个环境各采 36 次决策。切换到 System 1 时将 `hw` 设为 `system1_lut32` 并重新生成基线。

```bash
hw=system2_lut32
spec=configs/fast_qwen3_432.json
out=$(mktemp -d "runs/${hw}_c8.XXXXXX")
python -m dops_sb3.fixed_baselines "$spec" "$out/fixed.json" --workers 64 --hardware "$hw" &&
python -m dops_sb3.train --hardware "$hw" --workloads "$spec" --fixed-baselines "$out/fixed.json" \
  --variant C8 --hidden-size 64 --seed 0 --n-envs 64 --model-heads --reward-baseline pd \
  --ent-coef 0 --total-timesteps 1002240 --final-only --out "$out/ppo" &&
python -m dops_sb3.verify_run "$out/ppo" --workers 64 &&
python -m dops_sb3.serving.export_hetinfer "$out/ppo"
```

- [ServingEnv.step](dops_sb3/serving/env.py) 每个决策段接收一组九位动作。连续含有 Prefill 的批次共用一次决策，包括分块和混合批次。进入纯 Decode 后立即决策，之后每 `max(16, ceil(D / 16))` 个成功的纯 Decode forward 再决策。D 取段首参与 Decode 的请求中最大的目标输出长度。遇到新 Prefill 时提前结束当前 Decode 段。
- 每次 forward 仍独立选批、处理内存和计时。容量回退只缩批重试，沿用当前动作。PPO 奖励为本段累计耗时除以整批 PD 耗时后取负。忙率按上一整个决策段累计设备计算时间，先在同侧 rank 之间取平均，再除以该段时长。
- 同步工况的首个输出来自最后一个 Prefill 分块。BS 8、输入 512、输出 64 的 72 次 forward 分为 9、16、16、16、15 五段。训练日志的 `l` 等于 `prefill_decisions + decode_decisions`，`forwards` 单列。旧版逐次决策的训练日志和采样快照应使用原版环境读取。
- 正式训练预算单位为决策。同样的步数将执行更多 forward。部署到 Het-Infer 时也需要在调用策略的位置按上述规则复用动作，单头模型文件只包含网络。
- PD 在 NPU 执行 Prefill、PIM 执行 Decode。单条轨迹总奖励为 `−T策略 / T_PD`，加速比为 `T_PD / T策略`。全 NPU、全 PIM 和 PD 共用同一组工况与硬件。
- `--final-only` 保留周期评估和检查点。训练结束后只重放 Final。查看 `summary.json` 中的 `final`，导出的三个策略位于 `hetinfer/last_model/`。

## C8 和 C10 的对照

两个变体共用同一组热启动 PD 基线。将上面的 `--variant C8` 换成 `--variant C10`，使用新的输出目录。实验的 `experiment.json` 会记录输入顺序。模型编号只用于训练时选头，导出单头后直接输入下表的 8 维或 10 维。

| 位置 | 字段 | 定义 |
| --- | --- | --- |
| 1 | 累计时延 | 从首条请求到达算起的累计时间除以该工况完整的 PD 时延 |
| 2–3 | 设备忙率 | 上一决策段 NPU、PIM 的平均忙率，首段为零 |
| 4 | KV 长度 | 已到达且未完成的请求的平均历史长度，取 log1p |
| 5–7 | 请求规模 | 完整输入长度、目标输出长度和活跃请求数，分别取 log1p。异长批次用活跃请求的最大输入和最大目标输出 |
| 8 | 阶段 | 纯 Decode 为 1，含 Prefill 为 0 |
| 9–10 | 仅 C10 | NPU、PIM 此时已用字节分别除以各自单 rank 容量，已释放临时工作区 |

C22 保留为相同 8 维加两侧 7 类权重驻留率。旧版不同输入宽度的模型继续使用原实验源码。新模型部署需要在运行时实现同样的分段、状态构造和 PD 分母。

博雅一号从独立实验目录提交 `sbatch source/slurm/fast_state_boya.sh C10`。目录内准备好 `source/`、`fixed.json`、`logs/` 和 `runs/`。加 `--smoke` 可单独短测。正式作业到达时限前按完整 rollout 保存，并用原任务号重排。

## 独立回放 Bifocal

[Bifocal](dops_sb3/serving/run_bifocal.py) 在完整计算图上逐节点打分，不经过 PPO 动作接口。每个系统覆盖 3 个模型、4 个 BS，输入与输出长度分别取 128、512、1024、2048、4096，共 300 组。输入表只复用训练配置的调度设置。比较时使用同一分片执行器的 `--pd`。

以下命令先生成两套系统的完整输入表，再用 System 2 的 8B 示例核对前两次 forward 的节点顺序、设备和计时。

```bash
r=$(mktemp -d runs/bifocal.XXXXXX)
gcc -O3 -std=c11 -ffp-contract=off -fPIC -shared \
  dops_sb3/serving/bifocal_kernel.c -lm -o "$r/verified.so"
python -m dops_sb3.serving.bifocal_inputs "$r/input"
cat > "$r/params.json" <<'JSON'
{"system2_lut32_8b":{"Bifocal":{"h":2,"gamma":0.275,"amort_alpha":0,
"fixed_prefill":false,"rank_first_decode":true,"lambda":0,"eta":0,"plan_hint_max":1}}}
JSON
python -m dops_sb3.serving.run_bifocal "$r" --system 2 --model 8b --case 1 128 128 --pd
python -m dops_sb3.serving.run_bifocal "$r" --system 2 --model 8b --case 1 128 128 \
  --params "$r/params.json" --check 0 1 --forward 1 --csv "$r/first_decode.csv"
```

当前批量核要求 `lambda=eta=0` 且 `h` 为 1 至 6。全程调用 Python 原版打分时，用 `--original "$r/params.json"` 替换 `--params "$r/params.json" --check 0 1`。修改硬件或调度设置后需重新生成输入表。
