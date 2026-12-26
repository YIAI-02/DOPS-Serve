"""原版或驻留感知 Bifocal 参数扫描，按三轮固定计划的热启动均值排序。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

from .bifocal_admission import measure_admitted
from .bifocal_warm import ENV, PARAMS, batches
from .execution import HARDWARE, QWEN3, ROOT, ensure_new_output, model_shapes, refresh_stride, workload_key


def measure(folder, case, name, params, *, resident=False, fixed_plans=None, environment=ENV):
    start = time.monotonic()
    rows = []
    info = {}
    replay_params = params
    columns = params or {}
    if name == "PPO":
        columns = {}
    elif fixed_plans is not None:
        # 两阶段计划已确定。只用 Decode 参数配置上下文，回放中不再选设备。
        replay_params = params["decode"]
        columns = {f"{phase}_{k}": v for phase, knobs in params.items() for k, v in knobs.items()}
    elif resident and name != "PD":
        from .bifocal_resident import propose
        fixed_plans, info = propose(case, params, environment)
    replay = {"initial_plans": fixed_plans} if fixed_plans is not None else {}
    method = name if name in ("PD", "PPO") else "Bifocal"
    for row in batches(method, *case, 3,
                       fixed_plan=True, keep_plans=True, params=replay_params, environment=environment, **replay):
        plans = row.pop("plans")
        if not rows:
            first = plans
            assert not any(row["resident_before_B"].values())
        else:
            assert plans == first
            assert rows[-1]["resident_after_B"] == row["resident_before_B"]
        rows.append(row)
    assert [r["round"] for r in rows] == [0, 1, 2, 3]
    if name == "PPO" and not math.isclose(rows[0]["total_ms"], params["latency_s"] * 1000, rel_tol=1e-10):
        raise ValueError("Cold replay differs from the saved PPO evaluation")
    with gzip.open(folder / f"{name}.json.gz", "xt", compresslevel=2) as f:
        json.dump(dict(name=name, params=params, plans=first, rounds=rows, **info), f)
    warm = rows[1:]
    return dict(name=name, **columns, cold_ms=rows[0]["total_ms"],
                **{f"warm{r['round']}_ms": r["total_ms"] for r in warm},
                warm_mean_ms=mean(r["total_ms"] for r in warm),
                warm_prefill_ms=mean(r["prefill_ms"] for r in warm),
                warm_decode_ms=mean(r["decode_ms"] for r in warm),
                warm_weight_B=mean(r["prefill_weight_B"] + r["decode_weight_B"] for r in warm),
                wall_s=time.monotonic() - start)


def ppo_plans(run, cfg, cases):
    """从指定运行提取 Final 决策，冷启动核对后只重放固定计划。"""
    saved = json.loads((run / "environment_config.json").read_text())
    variant = cfg["model_variant"]
    shapes = json.loads((run / "model_shapes.json").read_text())
    if (dict(saved, model_variant=variant) != cfg or
            shapes.get(variant) != model_shapes([cfg])[variant]):
        raise ValueError("PPO and Bifocal require identical hardware, timing and model shapes")
    workloads = json.loads((run / "workloads.json").read_text())
    if "serving" in workloads:
        raise ValueError("Serving actions are per forward. They cannot be replayed as fixed Decode segments")
    cap = workloads.get("max_refresh_interval")
    final = json.loads((run / "summary.json").read_text())["final"]["workloads"]
    records = {}
    for b, p, d in cases:
        key = workload_key(dict(model_variant=variant, batch=b, prefill_len=p, decode_len=d))
        if key not in final or refresh_stride(d, cap) != 4:
            raise ValueError(f"No matching PPO workload with four-token refresh: {key}")
        records[b, p, d] = {k: final[key][k] for k in ("actions", "latency_s")}
    return records


def rank(rows):
    pd = rows["PD"]["warm_mean_ms"]
    ordered = sorted(rows.values(), key=lambda r: (r["warm_mean_ms"], r["name"]))
    for row in ordered:
        row["speedup_vs_PD"] = pd / row["warm_mean_ms"]
        row["reduction_vs_PD_pct"] = 100 * (1 - row["warm_mean_ms"] / pd)
    return ordered


def write_rows(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident", action="store_true", help="按可驻留权重规划，另起空缓存回放")
    parser.add_argument("--admission", action="store_true", help="按 PIM 容量分批，回放共用权重缓存，输出实际批大小和总时延")
    parser.add_argument("--candidates", type=Path, help="自定义候选，省略时使用对应 Fast 系统和模型的参数")
    parser.add_argument("--ppo-run", type=Path, help="同一环境的 PPO Final 固定计划，可与 PD 和 Bifocal 同时回放")
    parser.add_argument("--case", type=int, nargs=3, action="append", metavar=("BS", "P", "D"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hardware", choices=HARDWARE, help="指定论文系统即启用驻留感知规划。省略时沿用历史 ATLAS 16ch 工况")
    parser.add_argument("--model-variant", choices=QWEN3, default=QWEN3[0])
    args = parser.parse_args()
    if args.admission and (not args.hardware or args.ppo_run):
        parser.error("--admission 用于论文系统的 PD 与驻留感知 Bifocal 比较")
    if not args.hardware and (args.ppo_run or args.model_variant != QWEN3[0]):
        parser.error("PPO 回放和 Qwen3 模型选择需要 --hardware")
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("请设置 PYTHONHASHSEED=0")
    cases = list(map(tuple, args.case or [(4, 128, 16)]))
    if args.candidates is None:
        if not args.hardware:
            parser.error("省略 --hardware 时需要 --candidates")
        size = args.model_variant.removeprefix("qwen3-")
        profile = args.hardware.removesuffix("_vector32")
        args.candidates = ROOT / "configs/fast_bifocal" / f"{profile}_{size}.json"
    candidates = json.loads(args.candidates.read_text())
    if args.workers < 1 or len(set(cases)) != len(cases) or any(min(c) < 1 for c in cases):
        parser.error("工况必须互异，批大小、长度和并行度必须为正")
    flags = {"rank_first_decode", "fixed_prefill"}
    if not candidates or any(k in ("PD", "PPO") or not k.isidentifier() or set(p) - flags != set(PARAMS)
                             or any(not isinstance(p[f], bool) for f in flags & p.keys())
                             for k, p in candidates.items()):
        parser.error("请提供六个参数，可额外指定布尔值 rank_first_decode 和 fixed_prefill。PD 和 PPO 是保留名称")
    out = ensure_new_output(args.out)
    cfg = json.loads((ROOT / HARDWARE.get(args.hardware, ENV)).read_text())
    if args.hardware:
        cfg["model_variant"] = args.model_variant
    ppo = ppo_plans(args.ppo_run, cfg, cases) if args.ppo_run else {}
    out.mkdir(parents=True, exist_ok=False)
    environment = out / "environment.json"
    environment.write_text(json.dumps(cfg, indent=2))
    spec = dict(params=candidates, cases=cases, seed=0, refresh_interval=4, warm_rounds=3,
                fixed_plan=True, resident=bool(args.hardware) or args.resident, objective="mean(total_ms[1:4])",
                environment=cfg)
    if args.admission:
        spec["admission"] = True
    if ppo:
        spec["ppo_run"] = str(args.ppo_run)
    (out / "spec.json").write_text(json.dumps(spec, indent=2))
    folders = {c: out / "b{}_p{}_d{}".format(*c) for c in cases}
    if not args.admission:
        for folder in folders.values():
            folder.mkdir()
    records = {c: {} for c in cases}
    with ProcessPoolExecutor(args.workers) as pool, (out / "results.jsonl").open("x") as log:
        pending = {}
        for c in cases:
            for k, p in {"PD": None, **candidates}.items():
                if args.admission:
                    task = pool.submit(measure_admitted, c, k, p, environment)
                else:
                    task = pool.submit(measure, folders[c], c, k, p, resident=spec["resident"], environment=environment)
                pending[task] = c
        for c, actions in ppo.items():
            pending[pool.submit(measure, folders[c], c, "PPO", actions, environment=environment)] = c
        for i, f in enumerate(as_completed(pending), 1):
            case = pending[f]
            row = f.result()
            print(json.dumps(dict(case=case, **row)), file=log, flush=True)
            records[case][row["name"]] = row
            print(i, len(pending), folders[case].name, row["name"],
                  round(row["warm_mean_ms"], 6), round(row["wall_s"], 1), flush=True)
            if not args.admission and len(records[case]) == len(candidates) + 1 + int(bool(ppo)):
                write_rows(folders[case] / "ranking.csv", rank(records[case]))
    write_rows(out / "all.csv", [dict(batch=b, prompt=p, decode=d, **r)
                                for b, p, d in cases for r in rank(records[b, p, d])])


if __name__ == "__main__":
    main()
