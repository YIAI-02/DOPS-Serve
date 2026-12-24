"""原版或驻留感知 Bifocal 参数扫描，按三轮固定计划的热启动均值排序。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import mean
import time

from .bifocal_warm import ENV, PARAMS, batches
from .execution import ROOT, ensure_new_output


def measure(folder, case, name, params, *, resident=False, fixed_plans=None):
    start = time.monotonic()
    rows = []
    info = {}
    replay_params = params
    columns = params or {}
    if fixed_plans is not None:
        # 两阶段计划已确定。只用 Decode 参数配置上下文，回放中不再选设备。
        replay_params = params["decode"]
        columns = {f"{phase}_{k}": v for phase, knobs in params.items() for k, v in knobs.items()}
    elif resident and name != "PD":
        from .bifocal_resident import propose
        fixed_plans, info = propose(case, params)
    replay = {"initial_plans": fixed_plans} if fixed_plans is not None else {}
    for row in batches("PD" if name == "PD" else "Bifocal", *case, 3,
                       fixed_plan=True, keep_plans=True, params=replay_params, **replay):
        plans = row.pop("plans")
        if not rows:
            first = plans
            assert not any(row["resident_before_B"].values())
        else:
            assert plans == first
            assert rows[-1]["resident_after_B"] == row["resident_before_B"]
        rows.append(row)
    assert [r["round"] for r in rows] == [0, 1, 2, 3]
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
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--case", type=int, nargs=3, action="append", metavar=("BS", "P", "D"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("请设置 PYTHONHASHSEED=0")
    cases = list(map(tuple, args.case or [(4, 128, 16)]))
    candidates = json.loads(args.candidates.read_text())
    if args.workers < 1 or len(set(cases)) != len(cases) or any(min(c) < 1 for c in cases):
        parser.error("工况必须互异，批大小、长度和并行度必须为正")
    if not candidates or any(k == "PD" or not k.isidentifier() or set(p) != set(PARAMS)
                             for k, p in candidates.items()):
        parser.error("请为每个原版候选提供六个参数，PD 是保留名称")
    out = ensure_new_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    spec = dict(params=candidates, cases=cases, seed=0, refresh_interval=4, warm_rounds=3,
                fixed_plan=True, resident=args.resident, objective="mean(total_ms[1:4])",
                environment=json.loads((ROOT / ENV).read_text()))
    (out / "spec.json").write_text(json.dumps(spec, indent=2))
    folders = {c: out / "b{}_p{}_d{}".format(*c) for c in cases}
    for folder in folders.values():
        folder.mkdir()
    records = {c: {} for c in cases}
    with ProcessPoolExecutor(args.workers) as pool, (out / "results.jsonl").open("x") as log:
        pending = {pool.submit(measure, folders[c], c, k, p, resident=args.resident): c
                   for c in cases for k, p in {"PD": None, **candidates}.items()}
        for i, f in enumerate(as_completed(pending), 1):
            case = pending[f]
            row = f.result()
            print(json.dumps(dict(case=case, **row)), file=log, flush=True)
            records[case][row["name"]] = row
            print(i, len(pending), folders[case].name, row["name"],
                  round(row["warm_mean_ms"], 6), round(row["wall_s"], 1), flush=True)
            if len(records[case]) == len(candidates) + 1:
                write_rows(folders[case] / "ranking.csv", rank(records[case]))
    write_rows(out / "all.csv", [dict(batch=b, prompt=p, decode=d, **r)
                                for b, p, d in cases for r in rank(records[b, p, d])])


if __name__ == "__main__":
    main()
