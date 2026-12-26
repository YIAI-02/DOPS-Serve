"""在 PPO 连续计时内核上运行备份原版 Bifocal；评分预算与 KV 预留分别记录。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
import warnings

from .execution import (QWEN3, ROOT, DECODE_LENGTH, REFRESH_TOKENS, PROMPT_LENGTH,
                        OPERATORS, PrefixExecution, SharedPlacement, cold_snapshot, full_replay,
                        ensure_new_output, make_evaluator, request_shape)

sys.path.insert(0, str(ROOT / "backend/src"))
import config
from scheduler import BifocalScheduler
from scheduler import scheduler_bifocal, scheduler_common
from .timing.placement_cost import ContinuousScheduler
from .timing.placement_evaluator import RequestShape


class ContinuousBifocal(BifocalScheduler, ContinuousScheduler):
    """保留原 Bifocal 决策，只接入与 PPO 相同的 collective 计时。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.score_calls = Counter()

    def _lookahead_window_estimate(self, *args, **kwargs):
        self.score_calls["lookahead"] += 1
        return super()._lookahead_window_estimate(*args, **kwargs)

    def _weight_reuse_bias(self, *args, **kwargs):
        value = super()._weight_reuse_bias(*args, **kwargs)
        self.score_calls["reuse_nonzero"] += int(value != 0)
        return value

    def _decode_phase_amortization_bias(self, *args, **kwargs):
        value = super()._decode_phase_amortization_bias(*args, **kwargs)
        self.score_calls["amort_nonzero"] += int(value != 0)
        return value



KNOBS = {
    "h": "SCHED_JOINT_LK_H",
    "gamma": "SCHED_JOINT_LK_GAMMA",
    "lambda": "SCHED_JOINT_LK_CONSIST_LAMBDA",
    "plan_hint_max": "SCHED_JOINT_LK_PLAN_HINT_MAX",
    "eta": "SCHED_WEIGHT_BIAS_ETA",
}
COARSE_AXES = {
    "h": [2, 3, 4], "gamma": [0.1, 0.2, 0.4, 0.6, 0.8],
    "lambda": [0.25, 1.0, 4.0], "plan_hint_max": [1, 3, 5],
    "eta": [1.0, 5.0, 10.0], "amort_alpha": [0.5, 1.0, 2.0, 4.0, 6.0],
}
FINE_AXES = {
    "h": [2, 3, 4], "gamma": [0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
    "lambda": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    "plan_hint_max": [1, 2, 3, 5, 8],
    "eta": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0],
    "amort_alpha": [0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0],
}


def key(params):
    return tuple(sorted(params.items()))


def bifocal_evaluator(params, seed, batch, prompt_length, reservation, environment, model_variant=None,
                      *, scheduler_class=ContinuousBifocal):
    # 后端通过 from-import 读取常量；同一 worker 的每次试验都更新实际使用的模块。
    for module in (config, scheduler_common, scheduler_bifocal):
        module.SCHED_JOINT_LK_ENABLE = True
        for name, field in KNOBS.items():
            setattr(module, field, params[name])
    workload = dict(batch=batch, prefill_len=prompt_length, decode_len=reservation)
    evaluator = make_evaluator(model_variant, environment=environment, workload=workload if environment else None)
    base = evaluator.initial.scheduler
    scheduler = scheduler_class(base.cluster, base.cost, base.label,
                                batch=batch, seq_len=prompt_length,
                                buffer=base.buffer, rand_seed=seed)
    scheduler.reset_state()
    scheduler.rank_first_decode = params.get("rank_first_decode", False)
    scheduler.set_storage_format_map(dict(base.storage_fmt_map))
    evaluator.initial.scheduler = scheduler
    return evaluator


def bifocal_batch(evaluator, snapshot, params, prompt_length, decode_length, budget, refresh_interval,
                  *, save_plans, record_traffic, fixed_plans=None):
    """沿用传入快照上的设备时钟和权重，可按阶段复用第 0 轮的分配。"""
    scheduler, graph = snapshot.scheduler, evaluator.compiler.dag
    phases, plans, phase_stats = [], [], []
    plan = None
    for step in range(decode_length + 1):
        phase, token = ("prefill", -1) if step == 0 else ("decode", step - 1)
        shapes = request_shape(snapshot, phase, prompt_length)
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
            # 与备份 reference.run_native 一致：网格传声明长度，泛化单独传 4096。
            scheduler.set_decode_context(cur_token_idx=token, total_decode_tokens=budget,
                cfg={"decode_amort_enable": params.get("amort_enable", True),
                     "decode_amort_alpha": params["amort_alpha"],
                     "decode_amort_rmin": 1, "decode_amort_reuse_prob": 1.0})
        if step == 0 or token % refresh_interval == 0:
            if fixed_plans is not None:
                plan = fixed_plans[step]
                schedule = scheduler.schedule_with_plan(graph, phase, plan)
            elif step == 0 and params.get("fixed_prefill", False):
                # 与 PD 共用 NPU Prefill；Decode 从本轮写入的 KV 和权重状态继续规划。
                plan = SharedPlacement(evaluator).plan([0] * len(OPERATORS))
                schedule = scheduler.schedule_with_plan(graph, phase, plan)
            else:
                schedule = scheduler.schedule(graph, phase)
                plan = scheduler.export_fixed_plan(schedule)
            if save_plans:
                plans.append({"step": step, "plan": plan})
        else:
            schedule = scheduler.schedule_with_plan(graph, phase, plan)
        end = max(snapshot.now, scheduler.makespan(schedule),
                  *scheduler.avail.values(), *scheduler.comm.timeline_end.values())
        assert all(task.start >= snapshot.now - 1e-14 for task in schedule)
        if record_traffic:
            traffic = Counter()
            for event in scheduler.stats.comm_events:
                traffic[event["tag"]] += event["bytes"]
            phase_stats.append({"step": step, "bytes_by_transfer": dict(traffic),
                                "peak_bytes": dict(scheduler.peak_runtime_bytes)})
        phases.append((end - snapshot.now) * 1000)
        snapshot.now = end
        for request in shapes:
            snapshot.kv_written_tokens[request.request_id] += request.query_len
        scheduler.reset_state(clear_caches=False)
    return phases, plans, phase_stats


def run_trial(params, seed, save_plans=False, *, prompt_length=PROMPT_LENGTH, batch=1,
              decode_length=DECODE_LENGTH, save_profiles=True, model_variant=None,
              max_refresh_interval=None, refresh_interval=REFRESH_TOKENS,
              reserved_decode_tokens=None, score_decode_budget=None, environment=None):
    """运行备份原版：KV 预留、评分预算、刷新间隔分别传入，不替换原评分公式。"""
    begin = time.perf_counter()
    if params.get("far_mode", "original") not in ("original", "legacy"):
        raise ValueError("当前入口已恢复原版 Bifocal；新版 far 参数请使用 preserved 中的历史实现")
    reservation = decode_length if reserved_decode_tokens is None else reserved_decode_tokens
    budget = decode_length if score_decode_budget is None else score_decode_budget
    if reservation < decode_length or budget < decode_length:
        raise ValueError("KV 预留和评分预算均不能小于实际 decode 长度")
    if refresh_interval < 1 or (max_refresh_interval is not None and refresh_interval > max_refresh_interval):
        raise ValueError("refresh_interval 必须在允许的刷新上限内")
    evaluator = bifocal_evaluator(params, seed, batch, prompt_length, reservation, environment, model_variant)
    snapshot = cold_snapshot(evaluator, prompt_length, batch, reservation)
    scheduler = snapshot.scheduler
    phases, plans, phase_stats = bifocal_batch(
        evaluator, snapshot, params, prompt_length, decode_length, budget, refresh_interval,
        save_plans=save_plans, record_traffic=environment and save_plans)
    result = {"method": "bifocal_original", "prompt_length": prompt_length, "batch": batch,
              "decode_length": decode_length, "params": dict(params), "seed": seed,
              "total_ms": snapshot.now * 1000, "prefill_ms": phases[0],
              "decode_ms": sum(phases[1:]), "refresh_interval": refresh_interval,
              "reserved_decode_tokens": reservation, "score_decode_budget": budget,
              "wall_s": time.perf_counter() - begin, "score_calls": dict(scheduler.score_calls)}
    if environment:
        result.update(environment=str(environment), model_variant=evaluator.config["model_variant"])
        if save_plans:
            result["phase_stats"] = phase_stats
    if model_variant is not None:
        result.update(model_variant=model_variant, max_refresh_interval=max_refresh_interval)
    if save_plans:
        result.update(phases_ms=phases, plans=plans)
    return result


def verify_replay(result):
    prompt_length, batch = result.get("prompt_length", PROMPT_LENGTH), result.get("batch", 1)
    decode_length = result.get("decode_length", DECODE_LENGTH)
    reservation = result.get("reserved_decode_tokens", decode_length)
    environment = result.get("environment")
    workload = dict(batch=batch, prefill_len=prompt_length, decode_len=reservation)
    evaluator = make_evaluator(result.get("model_variant"), environment=environment, workload=workload if environment else None)
    snapshot = cold_snapshot(evaluator, prompt_length, batch, reservation)
    plans = {entry["step"]: entry["plan"] for entry in result["plans"]}
    for step in range(1 + decode_length):
        if step in plans:
            plan = plans[step]
        execution = PrefixExecution(evaluator, snapshot, "prefill" if step == 0 else "decode", prompt_length)
        # 列表调度允许自由拓扑序；仅替换导出的顺序，其余复用原完整执行内核。
        execution.order = tuple(plan["order"])
        start = snapshot.now
        execution.advance(plan["device_by_node"])
        assert execution.done
        if environment:
            assert math.isclose((snapshot.now - start) * 1000, result["phases_ms"][step], rel_tol=0, abs_tol=1e-9), step
    assert math.isclose(snapshot.now * 1000, result["total_ms"], rel_tol=0, abs_tol=1e-9)
    return snapshot.now * 1000


def export_tp_placement(result, out, *, project_shared=False):
    """导出原始分片。可选的九位多数表决单独从冷态回放，不参与 Bifocal 评分。"""
    prompt, batch = result["prompt_length"], result["batch"]
    reservation = result["reserved_decode_tokens"]
    evaluator = make_evaluator(result["model_variant"], environment=result["environment"],
                               workload=dict(batch=batch, prefill_len=prompt, decode_len=reservation))
    compiler = evaluator.compiler
    shards = evaluator.config["tp_qkv_effective"]
    count = evaluator.shape.layer_num * shards
    segments = {}
    with (out / "placement.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "layer", "shard", *OPERATORS])
        for entry in result["plans"]:
            mapping = entry["plan"]["device_by_node"]
            votes = Counter()
            for layer in range(evaluator.shape.layer_num):
                for shard in range(shards):
                    devices = [mapping[f"L{layer}_{op}_s{shard}"] for op in OPERATORS]
                    allowed = compiler.shard_devices[shard] if evaluator.config.get("pin_tp_shards") else compiler.devices
                    assert all(dev in allowed for dev in devices)
                    writer.writerow([entry["step"], layer, shard, *("NPU" if len(compiler.npus) == 1 and d == compiler.npus[0] else d for d in devices)])
                    if project_shared:
                        votes.update(op for op, d in zip(OPERATORS, devices) if d in compiler.pims)
            if project_shared:
                segments[entry["step"]] = [votes[op] for op in OPERATORS]
    if not project_shared:
        return

    placement = SharedPlacement(evaluator)
    snapshot = cold_snapshot(evaluator, prompt, batch, reservation)
    actions = [0] * len(OPERATORS)
    projected, times = [], []
    for step in range(result["decode_length"] + 1):
        if step in segments:
            # 每类算子在所有层和分片间投票。平票延续上一段，初值为 NPU。
            actions = [prev if 2 * n == count else int(2 * n > count)
                       for n, prev in zip(segments[step], actions)]
            plan = placement.plan(actions)
            projected.append({"step": step, "pim_counts": segments[step], "action": "".join(map(str, actions))})
        phase = "prefill" if step == 0 else "decode"
        shapes = request_shape(snapshot, phase, prompt)
        times.append(evaluator.evaluate(snapshot, plan, phase, shapes, inplace=True).duration_s * 1000)
    report = {"method": "shared_majority", "order": OPERATORS, "segments": projected,
              "phases_ms": times, "total_ms": snapshot.now * 1000}
    (out / "shared.json").write_text(json.dumps(report, indent=2) + "\n")


def coarse_candidates(count):
    rng = random.Random(20261112)
    values = []
    for h, gamma, eta in itertools.product([2, 3, 4], [0.1, 0.4, 0.8], [1.0, 5.0, 10.0]):
        values.append({"h": h, "gamma": gamma, "lambda": 1.0, "plan_hint_max": 3,
                       "eta": eta, "amort_alpha": 1.0})
    used = {key(p) for p in values}
    while len(values) < count:
        params = {name: rng.choice(axis) for name, axis in COARSE_AXES.items()}
        if key(params) not in used:
            values.append(params)
            used.add(key(params))
    return values[:count]


def fine_candidates(ranked, count, used):
    candidates = []
    # 各轴分别探索邻近值；再补充优胜区域内的组合，避免单项调参漏掉交互。
    for row in ranked[:3]:
        params = row["params"]
        for name, axis in FINE_AXES.items():
            near = sorted(axis, key=lambda value: abs(value - params[name]))
            for value in [v for v in near if v != params[name]][:2]:
                candidate = {**params, name: value}
                if key(candidate) not in used:
                    candidates.append(candidate)
                    used.add(key(candidate))
    rng = random.Random(20261113)
    while len(candidates) < count:
        params = dict(rng.choice(ranked[:3])["params"])
        for name in rng.sample(list(FINE_AXES), 2):
            near = sorted(FINE_AXES[name], key=lambda value: abs(value - params[name]))[:3]
            params[name] = rng.choice(near)
        if key(params) not in used:
            candidates.append(params)
            used.add(key(params))
    return candidates[:count]


def run_batch(pool, jobs, stage, out, records):
    futures = {pool.submit(run_trial, params, seed): index for index, (params, seed) in enumerate(jobs)}
    path = out / "results.jsonl"
    with path.open("a") as stream:
        for done, future in enumerate(as_completed(futures), 1):
            row = {**future.result(), "stage": stage, "index": futures[future]}
            records.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(f"{stage} {done}/{len(jobs)}: {row['total_ms']:.6f} ms; "
                  f"best={min(r['total_ms'] for r in records):.6f} ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--environment", help="单次分配的环境 JSON，路径相对 SB3_PPO_MultiModel")
    parser.add_argument("--project-shared", action="store_true", help="额外回放九位多数表决方案，独立输出 shared.json")
    parser.add_argument("--prompt-length", type=int, help="单组参数实验的输入长度")
    parser.add_argument("--batch", type=int, help="单组参数实验的同步请求数")
    parser.add_argument("--decode-length", type=int, help="单组参数实验的 decode token 数")
    parser.add_argument("--refresh-interval", type=int, default=REFRESH_TOKENS, help="外生 decode 重排间隔")
    parser.add_argument("--reserved-decode-tokens", type=int, help="KV 预留；省略时为定长基准的 decode-length")
    parser.add_argument("--score-decode-budget", type=int, help="原版摊销评分预算；省略时为 decode-length")
    parser.add_argument("--model-variant", choices=("1.8b", "4b", "7b", "14b", *QWEN3))
    parser.add_argument("--candidates", type=Path, help="使用已保存的参数列表继续搜索边界。")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--coarse", type=int, default=96)
    parser.add_argument("--refine", type=int, default=48)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    args.out = ensure_new_output(args.out)
    if (args.environment or args.model_variant) and (not args.params or args.check):
        parser.error("--environment 和 --model-variant 仅用于 --params 单次分配")
    cfg = json.loads((ROOT / args.environment).read_text()) if args.environment else {}
    if args.project_shared and not cfg.get("pin_tp_shards"):
        parser.error("--project-shared 需要指定固定 TP 分片的 --environment")
    if args.prompt_length is None:
        args.prompt_length = cfg.get("prefill_len", PROMPT_LENGTH)
    if args.decode_length is None:
        args.decode_length = cfg.get("decode_len", DECODE_LENGTH)
    if args.batch is None:
        args.batch = cfg.get("batch", 1)
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("请使用 PYTHONHASHSEED=0，以固定 ready 集合的遍历顺序。")
    if (args.prompt_length, args.batch, args.decode_length) != (PROMPT_LENGTH, 1, DECODE_LENGTH) and (not args.params or args.check):
        parser.error("多工况单次回放请使用 --params")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.check:
        params = json.loads((ROOT / "configs/bifocal.json").read_text())
        result = run_trial(params, 0, save_plans=True)
        replayed = verify_replay(result)
        (args.out / "checks.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"status": "passed", "implementation": "original_backup",
                          "total_ms": result["total_ms"], "replayed_ms": replayed}), flush=True)
        return
    if args.params:
        params = json.loads(args.params.read_text())
        result = run_trial(params, args.seed, save_plans=True, prompt_length=args.prompt_length,
                           batch=args.batch, decode_length=args.decode_length,
                           model_variant=args.model_variant, refresh_interval=args.refresh_interval,
                           environment=args.environment,
                           reserved_decode_tokens=args.reserved_decode_tokens, score_decode_budget=args.score_decode_budget)
        result["independent_replay_ms"] = verify_replay(result)
        (args.out / "result.json").write_text(json.dumps(result, indent=2))
        if cfg.get("tp_qkv", 1) > 1 and cfg["tp_qkv"] == cfg.get("tp_ffn"):
            export_tp_placement(result, args.out, project_shared=args.project_shared)
        print(json.dumps({k: v for k, v in result.items() if k not in ("plans", "phases_ms", "phase_stats", "future_profiles")}))
        return
    start = time.perf_counter()
    records = []
    coarse = json.loads(args.candidates.read_text()) if args.candidates else coarse_candidates(args.coarse)
    (args.out / "search_space.json").write_text(json.dumps({
        "objective": "full 64+64 request simulated latency", "coarse_axes": COARSE_AXES,
        "fine_axes": FINE_AXES, "amort_enable": True, "amort_rmin": 1,
        "amort_reuse_prob": 1, "coarse_candidates": coarse, "workers": args.workers,
        "refine_count": args.refine, "validation_top": args.top,
        "validation_seeds": [0, 1, 2], "declared_decode_budget_visible": True}, indent=2))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        run_batch(pool, [(p, 0) for p in coarse], "coarse", args.out, records)
        ranked = sorted(records, key=lambda r: (r["total_ms"], key(r["params"])))
        fine = fine_candidates(ranked, args.refine, {key(r["params"]) for r in records})
        (args.out / "fine_candidates.json").write_text(json.dumps(fine, indent=2))
        run_batch(pool, [(p, 0) for p in fine], "fine", args.out, records)
        ranked = sorted(records, key=lambda r: (r["total_ms"], key(r["params"])))
        top = [r["params"] for r in ranked[:args.top]]
        run_batch(pool, [(p, seed) for p in top for seed in (1, 2)], "validation", args.out, records)
    validated = []
    for params in top:
        rows = [r for r in records if key(r["params"]) == key(params)]
        times = [r["total_ms"] for r in rows]
        validated.append({"params": params, "mean_ms": statistics.mean(times),
                          "std_ms": statistics.stdev(times), "max_ms": max(times),
                          "seeds": [{"seed": r["seed"], "total_ms": r["total_ms"]} for r in rows]})
    validated.sort(key=lambda r: (r["mean_ms"], r["max_ms"], key(r["params"])))
    best = validated[0]
    (args.out / "best_params.json").write_text(json.dumps(best["params"], indent=2) + "\n")
    final = run_trial(best["params"], 0, save_plans=True)
    final["independent_replay_ms"] = verify_replay(final)
    (args.out / "best_seed0_plan.json").write_text(json.dumps(final, indent=2) + "\n")
    summary = {"best": best, "validated_candidates": validated,
               "unique_parameter_sets": len(coarse) + len(fine), "search_runs": len(records),
               "wall_s": time.perf_counter() - start, "all_pim_ms": 63.51781877121468,
               "ppo_best_ms": 63.41597837637215, "best_plan_replay_ms": final["independent_replay_ms"]}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "comparison.csv").open("w", newline="") as stream:
        parameter_names = sorted({k for row in records for k in row["params"]})
        fields = ["stage", "seed", *parameter_names, "prefill_ms", "decode_ms", "total_ms", "wall_s"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({"stage": row["stage"], "seed": row["seed"], **row["params"],
                             **{k: row[k] for k in ("prefill_ms", "decode_ms", "total_ms", "wall_s")}})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
