"""Replay native DOPS Bifocal against the frozen ABCD evaluation inputs."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import importlib.util
import json
import math
import multiprocessing as mp
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from dops_sb3.bifocal_search import KNOBS, verify_replay
from dops_sb3.execution import make_evaluator, cold_snapshot, request_shape, refresh_stride, workload_key
from dops_sb3.timing.placement_cost import ContinuousScheduler
import config
from scheduler import scheduler_common, scheduler_bifocal

spec = importlib.util.spec_from_file_location(
    "scheduler.native_bifocal_reference", Path(__file__).with_name("native_bifocal.py"))
native = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = native
spec.loader.exec_module(native)


class NativeContinuous(native.BifocalScheduler, ContinuousScheduler):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def save_plan(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as handle:
        json.dump(value, handle)
    temporary.replace(path)


def run_native(params, workload, score_budget):
    begin = time.perf_counter()
    model, prompt, batch, decode = (workload[k] for k in
                                  ("model_variant", "prefill_len", "batch", "decode_len"))
    for module in (config, scheduler_common, scheduler_bifocal, native):
        module.SCHED_JOINT_LK_ENABLE = True
        for name, field in KNOBS.items():
            setattr(module, field, params[name])
    evaluator = make_evaluator(model)
    base = evaluator.initial.scheduler
    scheduler = NativeContinuous(base.cluster, base.cost, base.label, batch=batch, seq_len=prompt,
                                 buffer=base.buffer, rand_seed=0)
    scheduler.reset_state()
    scheduler.set_storage_format_map(dict(base.storage_fmt_map))
    evaluator.initial.scheduler = scheduler
    # Keep the frozen PPO evaluation's KV reservation and decision opportunities.
    snapshot = cold_snapshot(evaluator, prompt, batch, decode)
    scheduler, graph = snapshot.scheduler, evaluator.compiler.dag
    stride = refresh_stride(decode, 256)
    phases, plans = [], []
    plan = None
    for step in range(decode + 1):
        phase, token = ("prefill", -1) if step == 0 else ("decode", step - 1)
        shapes = request_shape(snapshot, phase, prompt)
        scheduler.cost.configure_requests(phase, shapes)
        scheduler.seq_len = shapes[0].query_len + shapes[0].kv_len
        scheduler.stats.reset()
        scheduler.peak_runtime_bytes = {}
        scheduler.peak_activation_bytes = {}
        for device in scheduler.avail:
            scheduler.avail[device] = max(scheduler.avail[device], snapshot.now)
        for link in scheduler.comm.timeline_end:
            scheduler.comm.timeline_end[link] = max(scheduler.comm.timeline_end[link], snapshot.now)
        if step:
            scheduler.set_decode_context(cur_token_idx=token, total_decode_tokens=score_budget,
                cfg={"decode_amort_enable": True, "decode_amort_alpha": params["amort_alpha"],
                     "decode_amort_rmin": 1, "decode_amort_reuse_prob": 1.0})
        if step == 0 or token % stride == 0:
            schedule = scheduler.schedule(graph, phase)
            plan = scheduler.export_fixed_plan(schedule)
            plans.append({"step": step, "plan": plan})
        else:
            schedule = scheduler.schedule_with_plan(graph, phase, plan)
        end = max(snapshot.now, scheduler.makespan(schedule),
                  *scheduler.avail.values(), *scheduler.comm.timeline_end.values())
        assert all(task.start >= snapshot.now - 1e-14 for task in schedule)
        phases.append((end - snapshot.now) * 1000)
        snapshot.now = end
        for request in shapes:
            snapshot.kv_written_tokens[request.request_id] += request.query_len
        scheduler.reset_state(clear_caches=False)
    return {"method": "bifocal_original", "model_variant": model, "prompt_length": prompt,
            "batch": batch, "decode_length": decode, "reserved_decode_tokens": decode,
            "score_decode_budget": score_budget, "kv_reservation_policy": "legacy actual length",
            "refresh_interval": stride, "params": params, "seed": 0,
            "total_ms": snapshot.now * 1000, "prefill_ms": phases[0],
            "decode_ms": sum(phases[1:]), "phases_ms": phases, "plans": plans,
            "wall_s": time.perf_counter() - begin}


def execute(task):
    base, stage, shape, params, score_budget = task
    base = Path(base)
    workload = shape["workload"]
    key = workload_key(workload)
    result = run_native(params, workload, score_budget)
    begin = time.perf_counter()
    result["replayed_total_ms"] = verify_replay(result)
    result["replay_wall_s"] = time.perf_counter() - begin
    result["verified_replay"] = True
    save_plan(base / stage / "plans" / f"{key}.json.gz", result)
    row = {k: v for k, v in result.items() if k not in ("plans", "phases_ms")}
    row.update(workload=key, first_decode_ms=result["phases_ms"][1],
               ttft_ms=sum(result["phases_ms"][:2]), plan_count=len(result["plans"]))
    if stage == "arrival":
        times = np.cumsum(result["phases_ms"]) / 1000
        save(base / "arrival/profiles/bifocal_original" / f"{key}.json",
             {"workload": workload, "prefix_seconds": {str(n): float(times[n]) for n in shape["prefixes"]}})
    save(base / stage / "results" / f"{key}.json", row)
    return {"stage": stage, "workload": key, "total_ms": row["total_ms"],
            "verified_replay": True, "wall_s": row["wall_s"], "replay_wall_s": row["replay_wall_s"]}


def smoke(base, contract):
    w = {k: v for k, v in contract["smoke_grid"].items() if k != "expected_total_ms"}
    grid = run_native(contract["params_by_model"][w["model_variant"]], w, w["decode_len"])
    assert math.isclose(grid["total_ms"], contract["smoke_grid"]["expected_total_ms"], rel_tol=0, abs_tol=1e-9)
    grid["replayed_total_ms"] = verify_replay(grid)
    save_plan(base / "smoke/grid.json.gz", grid)
    shape = contract["smoke_arrival"]
    arrival = run_native(contract["params_by_model"][shape["workload"]["model_variant"]],
                         shape["workload"], contract["arrival_score_budget"])
    arrival["replayed_total_ms"] = verify_replay(arrival)
    save_plan(base / "smoke/arrival.json.gz", arrival)
    from dops_sb3 import arrival_generalization as evaluation
    evaluation._init_profile("pd", None, {}, 256, base / "smoke")
    key, times = evaluation._profile((shape["workload"], shape["prefixes"], 1.0))
    expected = read(Path(contract["reference_arrival"]) / "profiles/pd" / f"{key}.json")["prefix_seconds"]
    error = max(abs(times[n] - expected[n]) for n in times)
    assert error <= 1e-12
    receipt = {"native_grid_matches_previous_ms": grid["total_ms"],
               "native_grid_verified": True, "native_arrival_verified": True,
               "arrival_score_budget": arrival["score_decode_budget"],
               "arrival_kv_reservation": arrival["reserved_decode_tokens"],
               "pd_profile_max_error_s": error, "complete": True}
    save(base / "receipts/smoke.json", receipt)
    print(json.dumps(receipt), flush=True)


def profile(base, contract, workers, shard):
    tasks = []
    for w in read(base / "workloads.json")["train"]:
        tasks.append((str(base), "grid", {"workload": w}, contract["params_by_model"][w["model_variant"]], w["decode_len"]))
    for s in read(base / "arrival/shapes.json"):
        w = s["workload"]
        tasks.append((str(base), "arrival", s, contract["params_by_model"][w["model_variant"]], contract["arrival_score_budget"]))
    tasks.sort(key=lambda t: t[2]["workload"]["decode_len"] *
               {"1.8b": 1, "7b": 1.3, "14b": 2}[t[2]["workload"]["model_variant"]], reverse=True)
    assigned = tasks[shard::contract["shards"]]
    pending = [t for t in assigned if not (base / t[1] / "results" / f"{workload_key(t[2]['workload'])}.json").exists()]
    with mp.get_context("forkserver").Pool(workers) as pool:
        for done, row in enumerate(pool.imap_unordered(execute, pending), 1):
            print(json.dumps({"shard": shard, "done": done, "pending": len(pending), **row}), flush=True)
    save(base / "receipts" / f"profile_{shard:02d}.json", {"tasks": len(assigned), "complete": True})


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(base, contract):
    from dops_sb3 import arrival_generalization as evaluation
    for stage, expected in [("grid", 432), ("arrival", 10605)]:
        rows = [read(path) for path in (base / stage / "results").glob("*.json")]
        assert len(rows) == expected and all(row["verified_replay"] for row in rows)
        assert all(row["params"] == contract["params_by_model"][row["model_variant"]] for row in rows)
    evaluation.METHODS = ["pd", "bifocal_original"]
    save(base / "arrival/profiles/bifocal_original/complete.json",
         {"method": "bifocal_original", "shapes": 10605, "completed_at": datetime.now(timezone.utc).isoformat()})
    evaluation.aggregate(base / "arrival")
    (base / "arrival/report/README.md").write_text(
        "# 原版 Bifocal 到达回放\n\n"
        "复用 A2/B1/C1/D1 评估的 174 个场景、10,605 个批次形状及 PD 曲线。"
        "KV 预留及刷新间隔沿用旧评估；原版摊销评分上限为 4096。"
        "同一模型固定参数，计划未作事后修改，全部独立逐 token 回放。\n\n"
        "- [场景指标](metrics.csv)\n- [窗口指标](window_metrics.csv)\n"
        "- [原始计划](../plans)\n- [完整实验合同](../../contract.json)\n"
        "- [与冻结 PPO 的六方法对照](../../comparison/arrival_metrics.csv)\n\n"
        "沿用旧评估的已知长度假设，不宣称整个评估环境不知道真实输出长度。"
        "这是解析模拟结果，不包含 CPU 规划开销。\n")
    output = base / "comparison"
    output.mkdir(exist_ok=True)
    selected_rows = [row for row in csv.DictReader((base / "ppo_training.csv").open())
                     if int(row["seed"]) == contract["selected_ppo"][row["variant"]]]
    grid_rows = []
    for w in read(base / "workloads.json")["train"]:
        key = workload_key(w)
        matched = [row for row in selected_rows if row["workload"] == key]
        assert len(matched) == 4
        pd_s = float(matched[0]["pd_latency_s"])
        result = read(base / "grid/results" / f"{key}.json")
        values = [(row["variant"], int(row["seed"]), float(row["final_latency_s"])) for row in matched]
        values += [("pd", "", pd_s), ("bifocal_original", 0, result["total_ms"] / 1000)]
        for method, seed, total in values:
            grid_rows.append({**w, "workload": key, "method": method, "seed": seed,
                              "latency_s": total, "pd_latency_s": pd_s, "ratio_to_pd": total / pd_s})
    write_csv(output / "training_metrics.csv", grid_rows)
    for source_name, destination in [("ppo_arrival_metrics.csv", "arrival_metrics.csv"),
                                      ("ppo_arrival_windows.csv", "arrival_window_metrics.csv")]:
        old = list(csv.DictReader((base / source_name).open()))
        source = "metrics.csv" if destination == "arrival_metrics.csv" else "window_metrics.csv"
        new = list(csv.DictReader((base / "arrival/report" / source).open()))
        identity = lambda row: (row["case"], row.get("window", ""))
        old_pd = {identity(row): row for row in old if row["method"] == "pd"}
        new_pd = {identity(row): row for row in new if row["method"] == "pd"}
        assert old_pd == new_pd
        combined = [row for row in old if row["method"] in {"pd", "A", "B", "C", "D"}]
        combined += [row for row in new if row["method"] == "bifocal_original"]
        write_csv(output / destination, combined)
    aggregates = []
    for model in contract["params_by_model"]:
        for method in ["pd", "A", "B", "C", "D", "bifocal_original"]:
            ratios = [row["ratio_to_pd"] for row in grid_rows if row["model_variant"] == model and row["method"] == method]
            aggregates.append({"model_variant": model, "method": method,
                               "workloads": len(ratios), "mean_ratio_pd": statistics.mean(ratios)})
    write_csv(output / "training_by_model.csv", aggregates)
    save(output / "validation.json", {"grid_verified_plans": 432, "arrival_verified_plans": 10605,
         "arrival_scenarios": 174, "training_comparison_rows": len(grid_rows),
         "arrival_comparison_rows": 174 * 6, "arrival_window_comparison_rows": 174 * 8 * 6,
         "pd_metrics_identical_to_frozen_evaluation": True, "ppo_metrics_reused_without_changes": True,
         "contract": contract, "complete": True, "completed_at": datetime.now(timezone.utc).isoformat()})
    print(json.dumps(aggregates, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["smoke", "profile", "aggregate"])
    parser.add_argument("base", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    contract = read(args.base / "contract.json")
    if args.stage == "smoke":
        smoke(args.base, contract)
    elif args.stage == "profile":
        profile(args.base, contract, args.workers, args.shard)
    else:
        aggregate(args.base, contract)


if __name__ == "__main__":
    main()
