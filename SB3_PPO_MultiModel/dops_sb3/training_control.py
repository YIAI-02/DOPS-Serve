"""将原训练网格的 Initial、Final 和分配动作作为独立对照加入最终测试报告。"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from .arrival_generalization import read_json
from .execution import OPERATORS, ensure_new_output, workload_key
from .plot import write_csv
from .train import write_json


def report(out):
    out = ensure_new_output(out)
    selection = read_json(out / "selection.json")
    root = Path(selection["training_root"])
    chosen = read_json(root / "bifocal/selected.json")
    workloads, baselines = chosen["scope"]["workloads"], chosen["scope"]["baselines"]
    keys = {workload_key(w) for w in workloads}
    if (chosen["params"] != read_json(out / "bifocal_params.json")
            or chosen["scope"]["environment"] != read_json(out / "environment_config.json")
            or chosen["scope"]["model_shapes"] != read_json(out / "model_shapes.json")
            or not all(chosen["workloads"][key]["verified_replay"] for key in keys)):
        raise ValueError("训练内对照与冻结的模型、硬件或 Bifocal 参数不同")

    records, plans = [], {}
    for candidate in selection["candidates"]:
        variant, seed = candidate["variant"], candidate["seed"]
        selected = seed == selection["selected"][variant]["seed"]
        # 主表读取已冻结副本；其余 seed 仅用于观察训练改善是否一致，不重新选模。
        source = out / "models" / variant if selected else Path(candidate["source"])
        summary = read_json(source / "summary.json")
        if (read_json(source / "workloads.json")["train"] != workloads
                or (summary["variant"], summary["seed"]) != (variant, seed)
                or set(summary["initial"]["workloads"]) != keys
                or set(summary["final"]["workloads"]) != keys):
            raise ValueError(f"训练前后工况或策略身份不一致：{source}")
        for workload in workloads:
            key = workload_key(workload)
            initial, final = (summary[stage]["workloads"][key] for stage in ("initial", "final"))
            before, after = initial["actions"], final["actions"]
            changed = sum(a != b for a, b in zip(before, after, strict=True))
            references = {"initial": initial["latency_s"], "pd": baselines[key]["prefill_npu_decode_pim"]["latency_s"],
                          "bifocal": chosen["workloads"][key]["latency_s"],
                          "all_npu": baselines[key]["all_npu"]["latency_s"],
                          "all_pim": baselines[key]["all_pim"]["latency_s"]}
            record = {**workload, "workload": key, "variant": variant, "seed": seed, "selected": selected,
                      "final_latency_s": final["latency_s"],
                      **{f"{name}_latency_s": latency for name, latency in references.items()},
                      **{f"ratio_to_{name}": final["latency_s"] / latency for name, latency in references.items()},
                      "actions_changed": changed > 0, "changed_action_fraction": changed / len(after),
                      "initial_pim_fraction": fmean(before), "final_pim_fraction": fmean(after),
                      "same_as_all_npu": not any(after), "same_as_all_pim": all(after),
                      "same_as_pd": after == [0] * len(OPERATORS) + [1] * (len(after) - len(OPERATORS))}
            records.append(record)
            plans[(variant, seed, key)] = {"workload": workload, "initial": before, "final": after}

    models = list(dict.fromkeys(w["model_variant"] for w in workloads))
    statistics = []
    for candidate in selection["candidates"]:
        variant, seed = candidate["variant"], candidate["seed"]
        for model in [*models, "all"]:
            rows = [r for r in records if (r["variant"], r["seed"]) == (variant, seed)
                    and (model == "all" or r["model_variant"] == model)]
            row = {"model_variant": model, "variant": variant, "seed": seed,
                   "selected": seed == selection["selected"][variant]["seed"], "workloads": len(rows)}
            for name in ("initial", "pd", "bifocal", "all_npu", "all_pim"):
                row[f"mean_ratio_to_{name}"] = fmean(r[f"ratio_to_{name}"] for r in rows)
                row[f"mean_change_vs_{name}_pct"] = 100 * (row[f"mean_ratio_to_{name}"] - 1)
                row[f"faster_than_{name}_cases"] = sum(r[f"ratio_to_{name}"] < 1 for r in rows)
            row.update(changed_action_cases=sum(r["actions_changed"] for r in rows),
                       mean_changed_action_fraction=fmean(r["changed_action_fraction"] for r in rows),
                       distinct_final_plans=len({tuple(plans[(variant, seed, r["workload"])]["final"]) for r in rows}))
            for name in ("all_npu", "all_pim", "pd"):
                row[f"same_as_{name}_cases"] = sum(r[f"same_as_{name}"] for r in rows)
            statistics.append(row)

    operator_rows = []
    for variant, candidate in selection["selected"].items():
        seed = candidate["seed"]
        for model in models:
            group = [value for (v, s, _), value in plans.items()
                     if (v, s, value["workload"]["model_variant"]) == (variant, seed, model)]
            for phase, start, stop in (("prefill", 0, len(OPERATORS)), ("decode", len(OPERATORS), None)):
                for index, operator in enumerate(OPERATORS):
                    operator_rows.append({"variant": variant, "seed": seed, "model_variant": model,
                        "phase": phase, "operator": operator, "workloads": len(group),
                        **{f"{stage}_pim_fraction": fmean(fmean(p[stage][start:stop][index::len(OPERATORS)])
                                                        for p in group) for stage in ("initial", "final")}})

    destination = out / "training_control"
    destination.mkdir(exist_ok=False)
    write_csv(destination / "per_workload.csv", records)
    write_csv(destination / "by_model.csv", statistics)
    write_csv(destination / "operator_placement.csv", operator_rows)
    write_json(destination / "placements.json", {variant: {key: value for (v, s, key), value in plans.items()
        if (v, s) == (variant, candidate["seed"])} for variant, candidate in selection["selected"].items()})
    write_json(destination / "summary.json", {"completed_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_source": "existing deterministic Initial/Final evaluations; no fresh replay",
        "scope": "training workloads also used for model selection; not held-out generalization",
        "training_root": str(root), "workloads": len(workloads), "selected": selection["selected"],
        "bifocal_candidate": chosen["candidate"], "by_model": statistics})
    lines = ["# 原训练范围内的分配对照", "",
        f"覆盖全部 {len(workloads)} 个原训练工况，每模型 {len(workloads) // len(models)} 项。主表沿用到达负载测试已冻结的策略，其他 seed 单独保留。",
        "复用训练时已完成的 Initial/Final 确定性评估与动作记录，不重训、不重新选 seed，也不将这些记录称为新增独立测试或重新回放。",
        "", "逐工况计算 Final/对照，再等权平均；百分比为平均相对耗时变化，负数更快。Initial 是同一 seed 的未训练策略，不是均匀随机分配基线。",
        "", "| 模型 | 策略/seed | 相对Initial | 相对PD | 相对Bifocal | 相对全NPU | 相对全PIM | 快于Initial | 快于PD |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in statistics:
        if not row["selected"] or row["model_variant"] == "all":
            continue
        changes = " | ".join(f"{row[f'mean_change_vs_{name}_pct']:+.2f}%"
                             for name in ("initial", "pd", "bifocal", "all_npu", "all_pim"))
        lines.append(f"| {row['model_variant']} | {row['variant']}/{row['seed']} | {changes} | "
                     f"{row['faster_than_initial_cases']}/{row['workloads']} | {row['faster_than_pd_cases']}/{row['workloads']} |")
    lines += ["", "## 分配动作", "",
        "| 模型 | 策略/seed | 动作发生变化的工况 | 平均动作变化比例 | 不同Final分配序列数 | 与PD完全相同 |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in statistics:
        if row["selected"] and row["model_variant"] != "all":
            lines.append(f"| {row['model_variant']} | {row['variant']}/{row['seed']} | "
                f"{row['changed_action_cases']}/{row['workloads']} | {row['mean_changed_action_fraction']:.2%} | "
                f"{row['distinct_final_plans']} | {row['same_as_pd_cases']}/{row['workloads']} |")
    lines += ["", "动作变化只能证明分配行为发生变化；需结合耗时判断是否改善，不能据此证明最优性或泛化。",
        "算子PIM比例按每个工况的分配决策计算后等权平均，不是token加权比例、运行时间占比或设备利用率。",
        "训练网格也用于选模型和Bifocal参数，因此必须与新负载结果分开解释；不合并为一个总平均分。",
        "本表为单批次的解析模拟服务耗时，不包含到达排队、组批等待或算法CPU决策时间，不虚构请求级SLO结果。",
        "", "[各seed逐工况数据](per_workload.csv) · [各seed逐模型汇总](by_model.csv) · "
        "[算子分配比例](operator_placement.csv) · [冻结策略的原始动作](placements.json) · [来源与汇总](summary.json)",
        "", "[新到达负载泛化](../report/README.md) 单独保留。"]
    (destination / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Existing frozen arrival evaluation directory")
    print(report(parser.parse_args().out))
