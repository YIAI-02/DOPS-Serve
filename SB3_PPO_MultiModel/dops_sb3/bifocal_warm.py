"""同一工况重复提交独立批次，仅权重缓存和模拟时钟跨批次延续。"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from .bifocal_pd import pd_batch, shared_batch
from .bifocal_search import bifocal_batch, bifocal_evaluator
from .execution import HARDWARE, OPERATORS, ROOT, SharedPlacement, cold_snapshot, ensure_new_output, make_evaluator

ENV = "configs/atlas16_tp4.json"
PARAMS = json.loads((ROOT / "configs/bifocal_atlas_scan.json").read_text())["C78"]
GRID = list(product([1, 2, 4, 8, 16], [16, 32, 64, 128, 256, 512, 1024, 2048], [16, 32, 64, 128, 256, 512]))


def batches(method, batch, prompt, decode, warm_rounds, *, keep_plans=False, fixed_plan=False,
            params=PARAMS, initial_plans=None, environment=ENV):
    if method in ("PD", "PPO"):
        evaluator = make_evaluator(environment=environment, workload=dict(batch=batch, prefill_len=prompt, decode_len=decode))
    elif method in ("C78", "Bifocal"):
        evaluator = bifocal_evaluator(params, 0, batch, prompt, decode, environment)
    else:
        raise ValueError(method)
    snapshot = cold_snapshot(evaluator, prompt, batch, decode)
    scheduler = snapshot.scheduler
    cold_plans = initial_plans
    if method == "PPO":
        shared = SharedPlacement(evaluator)
        steps = [0, *range(1, decode + 1, 4)]
        actions = params["actions"]
        width = len(OPERATORS)
        if len(actions) != len(steps) * width:
            raise ValueError("PPO and Bifocal need the same decision interval")
        cold_plans = [{"step": step, "plan": shared.plan(actions[i*width:(i+1)*width])}
                      for i, step in enumerate(steps)]
    for index in range(warm_rounds + 1):
        start = snapshot.now
        before = {dev: c.used for dev, c in scheduler.buffer.device_cache.items()}
        if method == "PD":
            times, plans, stats = pd_batch(evaluator, snapshot, prompt, decode)
        elif method == "PPO":
            times, plans, stats = shared_batch(evaluator, snapshot, prompt, decode, cold_plans)
        else:
            scheduler.clear_decode_context()
            save_cold = fixed_plan and index == 0
            times, plans, stats = bifocal_batch(
                evaluator, snapshot, params, prompt, decode, decode, 4,
                save_plans=keep_plans or save_cold, record_traffic=True, fixed_plans=cold_plans)
            if save_cold:
                # 固定每个阶段的设备与执行顺序，实际耗时仍由当前批次的缓存状态决定。
                cold_plans = {entry["step"]: entry["plan"] for entry in plans}
        weights = [s["bytes_by_transfer"].get("weight_load", 0) for s in stats]
        duration = (snapshot.now - start) * 1000
        assert math.isclose(duration, sum(times), abs_tol=1e-8, rel_tol=0)
        assert len(snapshot.kv_written_tokens) == batch
        assert all(n == prompt + decode for n in snapshot.kv_written_tokens.values())
        after = {dev: c.used for dev, c in scheduler.buffer.device_cache.items()}
        row = dict(method=method, batch=batch, prompt=prompt, decode=decode, round=index,
                   total_ms=duration, prefill_ms=times[0], first_decode_ms=times[1], decode_ms=sum(times[1:]),
                   prefill_weight_B=weights[0], decode_weight_B=sum(weights[1:]),
                   resident_before_B=before, resident_after_B=after, phases_ms=times, loads_B=weights)
        if keep_plans:
            row["plans"] = plans
        for rid in list(snapshot.kv_reserved_tokens):
            evaluator.release(snapshot, rid)
        assert not snapshot.kv_written_tokens and scheduler.label.kv_total_bytes == 0
        if index < warm_rounds:
            for i in range(batch):
                evaluator.reserve(snapshot, f"round{index + 1}_request{i}", prompt, decode)
            assert after == {dev: c.used for dev, c in scheduler.buffer.device_cache.items()}
        yield row


def run_case(out, method, case, warm_rounds, save_plans=False, fixed_plan=False, environment=ENV):
    b, p, d = case
    name = f"b{b}_p{p}_d{d}_{method}"
    begin = time.monotonic()
    with (out / (name + ".jsonl")).open("x") as log:
        for row in batches(method, b, p, d, warm_rounds, keep_plans=save_plans, fixed_plan=fixed_plan, environment=environment):
            if save_plans:
                with gzip.open(out / f"{name}_r{row['round']}.json.gz", "wt") as stream:
                    json.dump(row.pop("plans"), stream)
            row["elapsed_s"] = time.monotonic() - begin
            print(json.dumps(row), file=log, flush=True)
            print(name, row["round"], round(row["total_ms"], 6), round(row["elapsed_s"], 1), flush=True)
    return name


def run_pair(out, case, warm_rounds, save_plans, fixed_plan=False, environment=ENV):
    for method in ("PD", "C78"):
        run_case(out, method, case, warm_rounds, save_plans, fixed_plan, environment)
    return case


def write_tables(out, cases, warm_rounds):
    """每行一轮原始记录或一组工况，热启动均值排除第 0 轮。"""
    details, totals = [], []
    for b, p, d in sorted(cases):
        row = dict(batch=b, prompt=p, decode=d)
        for method in ("PD", "C78"):
            path = out / f"b{b}_p{p}_d{d}_{method}.jsonl"
            runs = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(runs) == warm_rounds + 1
            for i, r in enumerate(runs):
                assert (r["batch"], r["prompt"], r["decode"], r["method"], r["round"]) == (b, p, d, method, i)
                assert len(r["phases_ms"]) == len(r["loads_B"]) == d + 1
                assert all(0 < t < math.inf for t in r["phases_ms"])
                assert abs(r["total_ms"] - r["prefill_ms"] - r["decode_ms"]) < 1e-8
                assert abs(sum(r["phases_ms"]) - r["total_ms"]) < 1e-8
                assert r["prefill_weight_B"] == r["loads_B"][0]
                assert r["decode_weight_B"] == sum(r["loads_B"][1:])
                if i:
                    assert runs[i - 1]["resident_after_B"] == r["resident_before_B"]
                else:
                    assert not any(r["resident_before_B"].values())
                keep = {k: v for k, v in r.items() if k not in ("phases_ms", "loads_B", "resident_before_B", "resident_after_B", "elapsed_s")}
                details.append(dict(**keep, cache_start_B=sum(r["resident_before_B"].values()),
                                    cache_end_B=sum(r["resident_after_B"].values())))
                label = f"warm{i}" if i else "cold"
                row[f"{method}_{label}_ms"] = r["total_ms"]
            row[f"{method}_warm_mean_ms"] = sum(r["total_ms"] for r in runs[1:]) / warm_rounds
        for s in ("cold", "warm_mean"):
            row[f"{s}_speedup"] = row[f"PD_{s}_ms"] / row[f"C78_{s}_ms"]
            row[f"{s}_reduction_pct"] = 100 * (1 - row[f"C78_{s}_ms"] / row[f"PD_{s}_ms"])
        totals.append(row)
    for name, data in [("rounds", details), ("cases", totals)]:
        with (out / f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warm-rounds", type=int, default=3)
    parser.add_argument("--save-plans", action="store_true", help="另存每轮完整计划")
    parser.add_argument("--fixed-plan", action="store_true", help="热启动沿用第 0 轮的分阶段分配和执行顺序")
    parser.add_argument("--case", type=int, nargs=3, metavar=("BS", "P", "D"), action="append")
    parser.add_argument("--hardware", choices=HARDWARE)
    args = parser.parse_args()
    environment = HARDWARE.get(args.hardware, ENV)
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("请设置 PYTHONHASHSEED=0")
    if args.warm_rounds < 1 or args.workers < 1:
        parser.error("热启动轮数及并行度必须为正")
    cases = list(map(tuple, args.case)) if args.case else GRID
    if len(set(cases)) != len(cases) or any(min(case) < 1 for case in cases):
        parser.error("工况必须互异，批大小和长度必须为正")
    out = ensure_new_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    spec = dict(cases=cases, params=PARAMS, seed=0, refresh_interval=4, warm_rounds=args.warm_rounds,
                fixed_plan=args.fixed_plan, environment=json.loads((ROOT / environment).read_text()))
    (out / "spec.json").write_text(json.dumps(spec, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_pair, out, case, args.warm_rounds, args.save_plans, args.fixed_plan, environment) for case in cases]
        for i, job in enumerate(as_completed(jobs), 1):
            print("completed", i, len(cases), job.result(), flush=True)
    write_tables(out, cases, args.warm_rounds)


if __name__ == "__main__":
    main()
