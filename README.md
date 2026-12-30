# DOPS · MICRO26 三模型 PPO 独立头实验

本分支保存 2026 年 12 月 21 日至 30 日在博雅一号完成的 A、B、C 六份训练。训练与模拟器源码采用实验目录中的版本，评估使用同一工况的 PD 耗时作为基准。所有 Final 模型都已在训练结束时重载并通过 432 个工况的复验。

[原始结果目录](DOPS-Serve-multihead/SB3_PPO_MultiModel/runs/ent0_env64) · [训练入口](DOPS-Serve-multihead/SB3_PPO_MultiModel/dops_sb3/train.py) · [分项数据](final.csv) · [提交记录](submission.csv) · [续训记录](recovery.csv)

## Final 耗时相对 PD 的变化

| 方案 | Seed 0 | Seed 1 | 两次均值 | 1.8B 均值 | 7B 均值 | 14B 均值 |
|---|---:|---:|---:|---:|---:|---:|
| A | −2.04% | −8.93% | −5.49% | −0.50% | −9.76% | −6.21% |
| B | −1.49% | +1.38% | −0.05% | −5.08% | −1.57% | +6.49% |
| C | −11.97% | −11.92% | **−11.95%** | −12.47% | −12.31% | −11.06% |

每个模型有 144 个工况。先对每个工况计算 `Final latency_s / PD latency_s`，等权取平均后减 1，再乘 100 转成百分数。分母取该工况 `baselines.json` 中的 `prefill_npu_decode_pim`。负值表示耗时降低。两次均值按 seed 0 和 1 等权计算，使用未舍入结果。

## 训练与结果

三种方案均使用按模型选择的策略头和价值头，熵系数为 0。每轮 64 个环境各采样 36 步，共 435 轮、1,002,240 步。A 和 B 使用算子级奖励，C 使用分段奖励。每份有 15 个周期检查点，间隔 66,816 步。

每份结果保存在 `DOPS-Serve-multihead/SB3_PPO_MultiModel/runs/ent0_env64/{A,B,C}/seed{0,1}/`。

| 文件 | 用途 |
|---|---|
| `last_model.zip`、`summary.json`、`verification.json` | 最终策略、Final 结果与模型重载验收 |
| `initial_model.zip`、`best/`、`checkpoints/`、`resume_*/` | 初始策略、最佳周期策略、周期检查点及发生重排时的恢复状态 |
| `eval/workloads.json`、`eval/evaluations.npz` | 周期评估。最后一次周期评估与最终更新后的 Final 分开记录 |
| `ppo_config.json`、`experiment.json`、`workloads.json`、`versions.json` | 实验参数、工况与依赖版本 |
| `progress.csv`、`train.monitor.csv`、`events.out.tfevents.*`、`figures/` | 训练曲线、回合记录、TensorBoard 事件和图表 |

C0 由原数组作业在 446,976 步保存后转交给 220339，随后由 220340 从 631,296 步接续并完成。C1 由原作业 216367_4 重排后完成，备用作业 220341 未执行。[logs](logs) 保存这六份训练的运行和验收日志。

## 在独立目录中复验

从仓库根目录运行。使用 Python 3.12 和 CPU 版 PyTorch，具体版本见各次训练的 `versions.json`。以下示例在临时副本中重载 C0，保留归档中的原始验收记录。完整复验会运行模拟器。

```bash
cd DOPS-Serve-multihead/SB3_PPO_MultiModel
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
work=$(mktemp -d)
cp -R runs/ent0_env64/C/seed0 "$work/C0"
python -m dops_sb3.verify_run "$work/C0" --workers 4
```

在相同工作目录和环境中可用下列命令从头训练 C0。输出写入新目录。

```bash
python -m dops_sb3.train --variant C --seed 0 --n-envs 64 --ent-coef 0 \
  --workloads configs/multimodel432.json --fixed-baselines ../../baselines.json \
  --model-heads --reward-baseline pd --reward-assignment operator \
  --total-timesteps 1002240 --final-only --out "$work/C0-new"
```

## 归档范围

仅保留这六份独立头训练及其对应的提交和续训记录。训练程序、模拟器、配置、模型和 240 个结果文件沿用博雅原件。已替换辅助脚本、对应测试和历史说明中的登录地址与账号，并移除日志中的账号路径和计算节点标识。使用集群专用脚本前请配置自己的 SSH 和 Slurm 环境。虚拟环境、主机系统库及缓存未打包。子目录的历史说明还涉及其他实验，本批实验以本页和各次训练的配置为准。
