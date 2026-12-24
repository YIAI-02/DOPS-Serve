"""在同一个 DOPS fast 环境下比较原始 Bifocal 和 PD。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import json
import math
import os
from pathlib import Path

from .bifocal_search import export_tp_placement, run_trial, verify_replay
from .execution import (OPERATORS, ROOT, SharedPlacement, cold_snapshot, ensure_new_output,
                        make_evaluator, request_shape)


def pd_batch(evaluator, snapshot, prompt, decode):
    shared = SharedPlacement(evaluator)
    # 沿用 train.baselines 的 prefill_npu_decode_pim，KV 和缓存跨阶段保留。
    plans = [{"step": i, "plan": shared.plan([i] * len(OPERATORS))} for i in (0, 1)]
    return shared_batch(evaluator, snapshot, prompt, decode, plans)


def shared_batch(evaluator, snapshot, prompt, decode, plans):
    by_step = {entry["step"]: entry["plan"] for entry in plans}
    times, stats = [], []
    for step in range(decode + 1):
        if step in by_step:
            plan = by_step[step]
        phase = "decode" if step else "prefill"
        result = evaluator.evaluate(snapshot, plan, phase,
                                    request_shape(snapshot, phase, prompt), inplace=True)
        times.append(result.duration_s * 1000)
        traffic = Counter()
        for event in result.comm_events:
            traffic[event["tag"]] += event["bytes"]
        stats.append(dict(step=step, bytes_by_transfer=dict(traffic), peak_bytes=result.peak_runtime_bytes))
    return times, plans, stats


def pd_trial(env, batch, prompt, decode):
    evaluator = make_evaluator(environment=env, workload=dict(batch=batch, prefill_len=prompt, decode_len=decode))
    snapshot = cold_snapshot(evaluator, prompt, batch, decode)
    times, plans, stats = pd_batch(evaluator, snapshot, prompt, decode)
    return dict(method="prefill_npu_decode_pim", model_variant=evaluator.config["model_variant"],
                environment=str(env), batch=batch, prompt_length=prompt, decode_length=decode,
                total_ms=snapshot.now * 1000, prefill_ms=times[0], decode_ms=sum(times[1:]),
                phases_ms=times, phase_stats=stats, plans=plans)


def trial(out, env, batch, prompt, decode, stride, seed, name, params):
    if params is None:
        result = pd_trial(env, batch, prompt, decode)
    else:
        result = run_trial(params, seed, save_plans=True, environment=env, batch=batch,
                           prompt_length=prompt, decode_length=decode, refresh_interval=stride)
    with gzip.open(out / f"{name}.json.gz", "wt") as stream:
        json.dump(result, stream)
    weights = [s["bytes_by_transfer"].get("weight_load", 0) for s in result["phase_stats"]]
    return dict(name=name, **(params or {}), total_ms=result["total_ms"], prefill_ms=result["prefill_ms"],
                decode_ms=result["decode_ms"], first_decode_ms=result["phases_ms"][1],
                later_decode_ms=sum(result["phases_ms"][2:]), prefill_weight_B=weights[0],
                decode_weight_B=sum(weights[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, default=Path("configs/atlas16_tp4.json"))
    parser.add_argument("--pin-tp-shards", action="store_true", help="可选对照，限定分片 j 使用 NPU 或 PIM j")
    parser.add_argument("--qk-sv-same-device", action="store_true", help="可选对照，要求 QK、Softmax、SV 同设备")
    parser.add_argument("--candidates", type=Path, default=ROOT / "configs/bifocal_atlas_scan.json")
    parser.add_argument("--select", nargs="+", help="只测试指定参数编号和 PD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--prompt-length", type=int)
    parser.add_argument("--decode-length", type=int)
    parser.add_argument("--refresh-interval", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("请使用 PYTHONHASHSEED=0 固定就绪队列的遍历顺序")
    cfg = json.loads((ROOT / args.environment).read_text())
    if args.pin_tp_shards:
        cfg["pin_tp_shards"] = True
    if args.qk_sv_same_device:
        cfg["qk_sv_same_device"] = True
    batch = cfg["batch"] if args.batch is None else args.batch
    prompt = cfg["prefill_len"] if args.prompt_length is None else args.prompt_length
    decode = cfg["decode_len"] if args.decode_length is None else args.decode_length
    if min(batch, prompt, decode, args.refresh_interval, args.workers) < 1:
        parser.error("批次、输入输出长度、刷新间隔和进程数必须为正")
    candidates = json.loads(args.candidates.read_text())
    if args.select:
        candidates = {key: candidates[key] for key in args.select}
    if not candidates or any(not key.isidentifier() or key == "PD" for key in candidates):
        parser.error("候选名称须为标识符，PD 是保留名称")
    out = ensure_new_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    environment = out / "environment.json"
    environment.write_text(json.dumps(cfg, indent=2) + "\n")
    if environment.is_relative_to(ROOT):
        environment = environment.relative_to(ROOT)
    jobs = {"PD": None, **candidates}
    (out / "spec.json").write_text(json.dumps(dict(environment=cfg, batch=batch, prompt_length=prompt,
        decode_length=decode, refresh_interval=args.refresh_interval, seed=args.seed, params=candidates), indent=2))
    with ProcessPoolExecutor(args.workers) as pool, (out / "results.jsonl").open("w") as log:
        futures = [pool.submit(trial, out, environment, batch, prompt, decode, args.refresh_interval,
                               args.seed, name, params) for name, params in jobs.items()]
        results = {}
        for f in as_completed(futures):
            row = f.result()
            results[row["name"]] = row
            print(json.dumps(row), file=log, flush=True)
            print(f"{len(results)}/{len(jobs)} {row['name']} {row['total_ms']:.6f} ms", flush=True)

    pd_ms = results["PD"]["total_ms"]
    for r in results.values():
        r["speedup_vs_pd"] = pd_ms / r["total_ms"]
        r["latency_reduction_pct"] = 100 * (1 - r["total_ms"] / pd_ms)
    ordered = sorted(results.values(), key=lambda r: (r["total_ms"], r["name"]))
    with (out / "ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in ordered for k in row)))
        writer.writeheader()
        writer.writerows(ordered)
    best = next(r for r in ordered if r["name"] != "PD")
    verified = {}
    for name in dict.fromkeys(("PD", next(iter(candidates)), best["name"])):
        with gzip.open(out / f"{name}.json.gz", "rt") as stream:
            result = json.load(stream)
        replayed = verify_replay(result)
        if name == best["name"]:
            export_tp_placement(result, out)
        if not math.isclose(replayed, results[name]["total_ms"], abs_tol=1e-9, rel_tol=0):
            raise AssertionError(name)
        verified[name] = replayed
    (out / "verified.json").write_text(json.dumps(verified, indent=2))
    print(json.dumps({"best": best, "verified": verified}), flush=True)


if __name__ == "__main__":
    main()
