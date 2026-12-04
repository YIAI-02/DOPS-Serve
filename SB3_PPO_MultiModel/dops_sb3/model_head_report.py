"""汇总十二份多头策略的全部 seed 和工况，不筛选策略或设置性能门槛。"""
import argparse
import json
from pathlib import Path

import numpy as np

from .execution import MODEL_VARIANTS, OPERATORS
from .plot import write_csv
from .train import write_json


def report(root):
    root = Path(root)
    rows, models, placements, budgets = [], [], [], []
    for variant in "ABCD":
        for seed in range(3):
            run = root / variant / f"seed{seed}"
            summary = json.loads((run / "summary.json").read_text())
            verified = json.loads((run / "verification.json").read_text())
            assert verified["verified"] and summary["model_heads"]
            assert summary["reward_baseline"] == summary["timeline_baseline"] == "pd"
            assert summary["actual_timesteps"] == summary["requested_timesteps"] == 1002240
            baselines = json.loads((run / "baselines.json").read_text())
            assert len(summary["final"]["workloads"]) == 432
            budgets.append({"variant": variant, "seed": seed,
                            **{key: summary[key] for key in ("actual_timesteps", "complete_episodes",
                                "complete_requests", "training_wall_s", "policy_parameters")}})
            for stage in ("initial", "final"):
                stage_rows = []
                for key, result in summary[stage]["workloads"].items():
                    fixed = baselines[key]
                    pd_time = fixed["prefill_npu_decode_pim"]["latency_s"]
                    row = {"variant": variant, "seed": seed, "stage": stage, "workload": key,
                           **{k: result[k] for k in ("model_variant", "prefill_len", "batch", "decode_len")},
                           "latency_ms": result["latency_s"] * 1000, "pd_ms": pd_time * 1000,
                           "ratio_to_pd": result["latency_s"] / pd_time,
                           "all_npu_speedup": fixed["all_npu"]["latency_s"] / result["latency_s"],
                           "ttft_ms": result["ttft_s"] * 1000,
                           "tpot_ms": result["tpot_s"] * 1000 if result["tpot_s"] is not None else None}
                    rows.append(row)
                    stage_rows.append(row)
                    plans = np.asarray(result["actions"]).reshape(-1, len(OPERATORS))
                    placements.append({"variant": variant, "seed": seed, "stage": stage,
                                       "workload": key, "model_variant": result["model_variant"],
                                       **{op: float(plans[:, index].mean()) for index, op in enumerate(OPERATORS)}})
                for model in (*MODEL_VARIANTS, "all"):
                    group = [row for row in stage_rows if model == "all" or row["model_variant"] == model]
                    models.append({"variant": variant, "seed": seed, "stage": stage, "model_variant": model,
                                   "workloads": len(group),
                                   "mean_latency_ms": float(np.mean([row["latency_ms"] for row in group])),
                                   "mean_ratio_to_pd": float(np.mean([row["ratio_to_pd"] for row in group]))})
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    write_csv(out / "per_workload.csv", rows)
    write_csv(out / "by_model.csv", models)
    write_csv(out / "operator_pim_fraction.csv", placements)
    write_csv(out / "training_budget.csv", budgets)
    write_json(out / "summary.json", {"runs": 12, "workloads_per_run": 432,
               "actual_timesteps": sum(row["actual_timesteps"] for row in budgets),
               "seed_selection": None, "performance_threshold": None,
               "scope": "432 training-grid workloads; CPU analytical simulator; no arrival evaluation"})
    lines = ["# 三模型专属输出头：十二份训练结果", "",
             "A/B/C/D 各保留 seed 0、1、2。以下是 Final 的逐工况 T/T_PD 等权均值；不选最佳 seed，不设性能门槛。",
             "432 项均为训练工况，结果来自 CPU 解析模拟，不代表未见负载泛化或真机测量。", "",
             "| 变体 | seed | 1.8B | 7B | 14B | 总体 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for budget in budgets:
        values = [next(row["mean_ratio_to_pd"] for row in models if row["stage"] == "final"
                       and row["variant"] == budget["variant"] and row["seed"] == budget["seed"]
                       and row["model_variant"] == model) for model in (*MODEL_VARIANTS, "all")]
        lines.append(f"| {budget['variant']} | {budget['seed']} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    lines += ["", "逐工况、逐模型、算子 PIM 比例和实际训练预算见同目录 CSV。完整逐段动作保留在各 run 的 summary.json。",
              "每份 run 的 figures/ 保留原生 loss、reward 与分模型训练曲线；Initial 和全部周期记录一并保留。", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
