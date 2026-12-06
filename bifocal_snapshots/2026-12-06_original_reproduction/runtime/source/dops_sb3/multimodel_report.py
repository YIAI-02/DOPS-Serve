"""汇总十二份共享策略与共用参数 Bifocal、PD，保留逐模型逐工况数据。"""
import argparse
import json
import shutil
import statistics
from pathlib import Path

from .execution import MODEL_VARIANTS, ensure_new_output, workload_key
from .plot import write_csv
from .train import write_json


def report(root):
    root = ensure_new_output(root)
    chosen = json.loads((root / "bifocal/selected.json").read_text())
    scope = chosen["scope"]
    workloads, baselines = scope["workloads"], scope["baselines"]
    keys = [workload_key(w) for w in workloads]
    runs, records, training = [], [], []
    for variant in "ABCD":
        for seed in range(3):
            path = root / variant / f"seed{seed}"
            summary = json.loads((path / "summary.json").read_text())
            spec = json.loads((path / "workloads.json").read_text())
            if (spec["train"] != workloads or spec["heldout"]
                    or json.loads((path / "model_shapes.json").read_text()) != scope["model_shapes"]
                    or json.loads((path / "baselines.json").read_text()) != baselines
                    or json.loads((path / "environment_config.json").read_text()) != scope["environment"]):
                raise ValueError(f"训练与 Bifocal 的实验设置不同：{path}")
            if summary["actual_timesteps"] < spec["training_timesteps"][variant] or summary["smoke"]:
                raise ValueError(f"正式报告需要完成预算的正式训练：{path}")
            if set(summary["final"]["workloads"]) != set(keys):
                raise ValueError(f"Final 工况覆盖不完整：{path}")
            runs.append((path, summary))
            training.append({"variant": variant, "seed": seed,
                             **{field: summary[field] for field in
                                ("actual_timesteps", "rollouts", "complete_episodes", "complete_requests",
                                 "training_epochs", "optimizer_steps", "training_wall_s")},
                             **{f"episodes_{model}": count for model, count in summary["model_episode_counts"].items()}})
    reward_baselines = {s.get("reward_baseline", "all_npu") for _, s in runs}
    if len(reward_baselines) != 1:
        raise ValueError("A/B/C/D must use the same reward baseline for joint selection")
    reward_reference = "PD" if reward_baselines == {"pd"} else "all_NPU"
    for workload in workloads:
        key = workload_key(workload)
        npu = baselines[key]["all_npu"]["latency_s"]
        pd = baselines[key]["prefill_npu_decode_pim"]["latency_s"]
        bifocal = chosen["workloads"][key]["latency_s"]
        if not chosen["workloads"][key]["verified_replay"]:
            raise ValueError(f"Bifocal 计划未经独立回放：{key}")
        values = [("PD", "", pd), ("Bifocal", "", bifocal)]
        values += [(s["variant"], s["seed"], s["final"]["workloads"][key]["latency_s"]) for _, s in runs]
        for method, seed, latency in values:
            records.append({**workload, "workload": key, "method": method, "seed": seed,
                            "latency_ms": latency * 1000, "normalized_latency": latency / npu,
                            "ratio_to_pd": latency / pd, "ratio_to_bifocal": latency / bifocal})
    models = list(dict.fromkeys(w["model_variant"] for w in workloads))
    statistics_rows = []
    for model in [*models, "all"]:
        for method in ["A", "B", "C", "D", "Bifocal", "PD"]:
            selected = [r for r in records if r["method"] == method
                        and (model == "all" or r["model_variant"] == model)]
            seeds = list(dict.fromkeys(r["seed"] for r in selected))
            row = {"model_variant": model, "method": method, "n_seeds": len(seeds)}
            for metric in ("normalized_latency", "latency_ms", "ratio_to_pd", "ratio_to_bifocal"):
                means = [statistics.mean(r[metric] for r in selected if r["seed"] == seed) for seed in seeds]
                row[f"mean_{metric}"] = statistics.mean(means)
                row[f"std_{metric}"] = statistics.stdev(means) if len(means) > 1 else ""
            statistics_rows.append(row)
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    write_csv(out / "per_workload.csv", records)
    write_csv(out / "by_model.csv", statistics_rows)
    write_csv(out / "training_budget.csv", training)
    winner, summary = min(runs, key=lambda pair: pair[1]["final"]["normalized_latency"])
    selected_model = out / "selected_model"
    selected_model.mkdir(exist_ok=True)
    shutil.copy2(winner / "last_model.zip", selected_model / "model.zip")
    for name in ("workloads.json", "model_shapes.json", "environment_config.json", "normalization.json", "ppo_config.json"):
        shutil.copy2(winner / name, selected_model / name)
    write_json(selected_model / "selection.json", {
        "variant": summary["variant"], "seed": summary["seed"], "source": str(winner),
        "model_order": MODEL_VARIANTS, "model_feature_transform": "one_hot",
        "criterion": f"lowest Final mean T/T_{reward_reference} across the {len(keys)} training cases",
        "normalized_latency": summary["final"]["normalized_latency"],
        "scope": "Three jointly trained model shapes; no unseen-model claim"})
    lines = ["# Qwen 三模型共享 PPO", "",
             "A/B/C/D 各三 seed；每份策略均覆盖三模型。以下是解析模拟耗时，不含策略或调度器的 CPU 决策开销。", "",
             "逐工况先除以对应全 NPU 耗时，再等权平均。相同步数下 C/D 的完整批次数约为 A/B 的九倍。", "",
             "| 模型 | 方法 | Final 归一化耗时均值 | seed 标准差 |", "| --- | --- | ---: | ---: |"]
    for row in statistics_rows:
        std = row["std_normalized_latency"]
        text_std = f"{std:.6f}" if isinstance(std, float) else "—"
        lines.append(f"| {row['model_variant']} | {row['method']} | {row['mean_normalized_latency']:.6f} | {text_std} |")
    lines += ["", f"Bifocal 共用参数：`{chosen['candidate']}`；所有选中计划已独立逐 token 回放。",
              f"交付候选：{summary['variant']} / seed {summary['seed']}，按共同训练工况 Final 选取。",
              "", "[逐工况比较](per_workload.csv) · [逐模型汇总](by_model.csv) · [实际训练预算](training_budget.csv) · [共享策略](selected_model/model.zip)",
              "", "本轮不设性能通过阈值；选参和选模型均使用该训练网格，未见 LLM 泛化需要另设留出实验。"]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(report(parser.parse_args().root))
