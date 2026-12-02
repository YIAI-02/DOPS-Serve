# Bifocal far-focus：2026-12-02 验证版本

2026-12-03 备份。这里保存的是完成三模型 432 个训练工况和 174 个到达场景验证的**原版 DOPS Bifocal**，包括实际使用的调度器、固定参数、连续计时适配脚本及冻结执行环境。

## 从哪里找 far-focus

- [native_bifocal.py](native_bifocal.py)：本轮实际使用的完整调度器。它与 [DOPS 原始提交中的文件](https://github.com/YIAI-02/DOPS/blob/efe6be2b6b3d668a2c95b3d7457635172a553764/src/scheduler/scheduler_bifocal.py) 内容完全一致，原有中文注释一并保留。
- `BifocalScheduler._weight_reuse_bias`：权重复用与设备驻留偏置。
- `BifocalScheduler._decode_phase_amortization_bias`：跨 token 的权重服务与迁移摊销。
- `BifocalScheduler.set_decode_context`：传入当前 token 和评分预算。
- `BifocalScheduler.schedule`：将上述偏置与 EFT、near lookahead 合成候选评分。
- [reference.py](reference.py)：本轮实际执行的适配和回放脚本，从执行记录原样恢复；`NativeContinuous` 和 `run_native` 是入口。脚本大小 14,125 字节，与原上传核对记录一致。
- [source/](source/)：实验使用的 107 个冻结执行器、后端、配置和测试文件。

`source/dops_sb3/bifocal_search.py` 还包含另一套 `FarFocusBifocal`。本轮只从该模块复用参数映射和独立回放工具，实际搜索类由 `reference.py` 加载上面的 `native_bifocal.py`。这份备份不将两套评分实现混用。

## 固定参数与预算规则

三个模型各自选参后都选中了同一组参数，完整值见 [params_by_model.json](params_by_model.json)：

| 参数 | 1.8B / 7B / 14B |
| --- | ---: |
| h | 2 |
| gamma | 0.5 |
| lambda | 0.25 |
| eta | 0.1 |
| amort_alpha | 1 |
| plan_hint_max | 3 |

- 网格的评分预算为事先声明的 decode 长度；到达泛化的评分预算为 4096。
- 保留原版调度器自身的摊销公式；`_remaining_decode_tokens()` 使用 `max(1, B - t)`。没有在这个版本中替换成后来讨论的另一套 far 公式。
- KV 预留沿用旧 PPO 评估：实际批次最大输出长度。
- 刷新间隔为 `min(256, ceil(actual_decode_length / 16))`。
- `seed=0`、`PYTHONHASHSEED=0`，共同执行器采用 continuous KV/forward/collective 计时。
- 这是沿用旧评估已知长度假设的实验，不能把评分预算 4096 解读成整个环境不知道实际输出长度。

[contract.json](contract.json) 保存原始实验合同，其中 HPC 路径是当时运行位置；[provenance.json](provenance.json) 记录源码来源及备份核对。

## 找回和检查这个版本

备份分支：`backup/bifocal-far-focus-2026-12-03`。使用该分支或备份提交的固定链接，可找回这里的全部文件。

在安装了 [source/requirements.txt](source/requirements.txt) 所列依赖的 Python 环境中，从本目录运行下面的单工况复现命令：

```bash
PYTHONHASHSEED=0 PYTHONPATH=source:. python - <<'PY'
import json
from reference import run_native
from dops_sb3.bifocal_search import verify_replay

params = json.load(open("params_by_model.json"))["1.8b"]
workload = {"model_variant": "1.8b", "prefill_len": 64, "batch": 1, "decode_len": 64}
result = run_native(params, workload, score_budget=64)
replayed = verify_replay(result)
assert abs(result["total_ms"] - 93.76161243417) <= 1e-9
print({"total_ms": result["total_ms"], "replayed_total_ms": replayed})
PY
```

历史 smoke 及全量回放记录保存在 [evidence/smoke.json](evidence/smoke.json) 和 [evidence/local_validation.json](evidence/local_validation.json)。本次备份保留源码原文，不修改算法。

`reference.py` 的全量 `smoke/profile/aggregate` 命令仍使用原实验目录结构；完整全量重跑还需要原来的请求、分批、PD 曲线与 PPO 指标。上述单工况入口不依赖这些 HPC 结果目录。

## 对应的验证结果

以下为逐工况或逐场景相对 PD 的耗时变化再等权平均，负数更快。

| 模型 | 144 个训练工况 | 58 个到达场景 |
| --- | ---: | ---: |
| 1.8B | −10.78% | −7.26% |
| 7B | −8.16% | −6.20% |
| 14B | −7.63% | −5.46% |

共 11,037 份计划通过独立回放，误差均为 0；复用的 PPO A2/B1/C1/D1 与 PD 指标未改变。完整分模型结果见 [训练汇总](evidence/grid_summary.csv)、[泛化汇总](evidence/arrival_by_model.csv)、[PPO 配对结果](evidence/ppo_vs_bifocal.csv)。

泛化 TPOT P95 的场景几何平均倍率仍为 PD 的 1.867/4.859/6.170 倍，不能将平均耗时优势推广到所有尾延迟指标。这些结果是解析模拟执行耗时，不含 CPU 规划开销。

完整原始计划、请求明细及报告保存在原 HPC 实验目录：`/ceph/home/bonan01/workspace/DOPSRT_SB3_PPO_MultiModel/runs/bifocal_original_abcd_20261202`。本备份保存恢复算法所需源码、参数和紧凑验收证据。
