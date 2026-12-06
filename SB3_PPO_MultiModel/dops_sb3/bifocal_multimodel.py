"""三模型 Bifocal 共用参数搜索：每项独立落盘，选中计划逐 token 回放。"""
import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

from .bifocal_search import run_trial, verify_replay
from .execution import ROOT, ensure_new_output, model_shapes, refresh_stride, workload_key
from .plot import write_csv
from .train import write_json


def load_scope(workload_path, candidate_path, baseline_path):
    spec = json.loads(workload_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    workloads = spec["train"] + spec["heldout"]
    shapes = model_shapes(workloads)
    environment = json.loads((ROOT / "configs/environment.json").read_text())
    if (baseline["workloads"] != workloads or baseline["model_shapes"] != shapes
            or baseline["environment"] != environment
            or baseline["max_refresh_interval"] != spec["max_refresh_interval"]):
        raise ValueError("Bifocal 与固定基线的模型、硬件或工况不一致")
    return {"workloads": workloads, "candidates": json.loads(candidate_path.read_text()),
            "model_shapes": shapes, "environment": environment,
            "max_refresh_interval": spec["max_refresh_interval"], "baselines": baseline["baselines"]}


def _trial(job):
    index, name, params, workload, cap = job
    result = run_trial(params, 0, prompt_length=workload["prefill_len"], batch=workload["batch"],
                       decode_length=workload["decode_len"], model_variant=workload["model_variant"],
                       refresh_interval=refresh_stride(workload["decode_len"], cap),
                       max_refresh_interval=cap, save_profiles=False)
    return {"index": index, "candidate": name, "workload": workload_key(workload), **result}


def jobs(scope):
    index = 0
    for name, params in scope["candidates"].items():
        for workload in scope["workloads"]:
            yield index, name, params, workload, scope["max_refresh_interval"]
            index += 1


def result_path(out, index, shards):
    return out / f"part_{index % shards:03d}" / "results" / f"{index:06d}.json"


def search(scope, out, workers, shard=0, shards=1):
    out = ensure_new_output(out)
    part = out / f"part_{shard:03d}"
    (part / "results").mkdir(parents=True, exist_ok=True)
    spec = {"scope": scope, "shards": shards}
    metadata = part / "spec.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != spec:
            raise ValueError("断点搜索不能改变参数集、模型、基线、工况或分片数")
    else:
        write_json(metadata, spec)
    pending = [job for job in jobs(scope) if job[0] % shards == shard
               and not result_path(out, job[0], shards).exists()]
    # 长输出优先进入进程池，减少末尾只剩最长工况的等待。
    pending.sort(key=lambda job: job[3]["decode_len"], reverse=True)
    with mp.get_context("forkserver").Pool(workers) as pool:
        for done, row in enumerate(pool.imap_unordered(_trial, pending), 1):
            path = result_path(out, row["index"], shards)
            temporary = path.with_suffix(".tmp")
            write_json(temporary, row)
            temporary.replace(path)
            print(f"part {shard}: {done}/{len(pending)} {row['candidate']} {row['workload']}", flush=True)


def rank(out):
    spec = json.loads((out / "part_000/spec.json").read_text())
    scope, shards = spec["scope"], spec["shards"]
    for shard in range(shards):
        if json.loads((out / f"part_{shard:03d}/spec.json").read_text()) != spec:
            raise ValueError("Bifocal 搜索分片的配置不一致")
    values = {name: {} for name in scope["candidates"]}
    for index, name, _, workload, _ in jobs(scope):
        row = json.loads(result_path(out, index, shards).read_text())
        values[name][workload_key(workload)] = row
    ranking = []
    for name, rows in values.items():
        normalized = [row["total_ms"] / 1000 / scope["baselines"][key]["all_npu"]["latency_s"]
                      for key, row in rows.items()]
        ranking.append({"candidate": name, "normalized_latency": sum(normalized) / len(normalized),
                        "mean_latency_ms": sum(row["total_ms"] for row in rows.values()) / len(rows)})
    ranking.sort(key=lambda row: (row["normalized_latency"], row["candidate"]))
    return scope, ranking, values[ranking[0]["candidate"]]


def _replay(job):
    params, workload, cap, expected_ms, path = job
    result = run_trial(params, 0, save_plans=True, save_profiles=False,
                       prompt_length=workload["prefill_len"], batch=workload["batch"],
                       decode_length=workload["decode_len"], model_variant=workload["model_variant"],
                       refresh_interval=refresh_stride(workload["decode_len"], cap),
                       max_refresh_interval=cap)
    if expected_ms is not None and not math.isclose(result["total_ms"], expected_ms, rel_tol=0, abs_tol=1e-9):
        raise AssertionError(f"选中参数重跑不一致：{workload_key(workload)}")
    replay_ms = verify_replay(result)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False)
    temporary.replace(path)
    return workload_key(workload), {**workload, "latency_s": replay_ms / 1000,
                                    "verified_replay": True}


def reference(workload_path, params_path, out, workers, shard=0, shards=1, limit=None):
    """固定一套参数生成并独立回放计划；不搜索参数、不加载或训练 PPO。"""
    out = ensure_new_output(out)
    spec = json.loads(workload_path.read_text())
    params = json.loads(params_path.read_text())
    workloads = (spec["train"] + spec["heldout"])[:limit]
    scope = {"workloads": workloads, "params": params, "shards": shards,
             "max_refresh_interval": spec["max_refresh_interval"],
             "environment": json.loads((ROOT / "configs/environment.json").read_text()),
             "model_shapes": model_shapes(workloads)}
    part = out / f"part_{shard:03d}"
    plans = part / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    metadata = part / "spec.json"
    if metadata.exists() and json.loads(metadata.read_text()) != scope:
        raise ValueError("参考回放恢复不能改变工况、参数、硬件、模型或分片数")
    write_json(metadata, scope)
    assigned = workloads[shard::shards]
    tasks = [(params, w, spec["max_refresh_interval"], None, plans / f"{workload_key(w)}.json.gz")
             for w in assigned if not (part / f"{workload_key(w)}.json").exists()]
    tasks.sort(key=lambda task: task[1]["decode_len"], reverse=True)
    with mp.get_context("forkserver").Pool(workers) as pool:
        for done, (key, row) in enumerate(pool.imap_unordered(_replay, tasks), 1):
            temporary = part / f"{key}.tmp"
            write_json(temporary, row)
            temporary.replace(part / f"{key}.json")
            print(f"reference part {shard}: {done}/{len(tasks)} {key} verified_replay=True", flush=True)
    write_json(part / "complete.json", {"workloads": len(assigned), "verified_replay": True})


def select(out, workers):
    out = ensure_new_output(out)
    scope, ranking, best = rank(out)
    if model_shapes(scope["workloads"]) != scope["model_shapes"]:
        raise ValueError("搜索后模型结构已改变，不能用当前后端回放")
    if json.loads((ROOT / "configs/environment.json").read_text()) != scope["environment"]:
        raise ValueError("搜索后硬件或计时设置已改变")
    write_csv(out / "ranking.csv", ranking)
    name = ranking[0]["candidate"]
    params = scope["candidates"][name]
    write_json(out / "best_shared_params.json", params)
    plans = out / "selected_plans"
    plans.mkdir(exist_ok=True)
    replay_jobs = [(params, w, scope["max_refresh_interval"], best[workload_key(w)]["total_ms"],
                    plans / f"{workload_key(w)}.json.gz") for w in scope["workloads"]]
    with mp.get_context("forkserver").Pool(workers) as pool:
        results = dict(pool.imap_unordered(_replay, replay_jobs))
    selected = {"candidate": name, "params": params, "scope": scope,
                "normalized_latency": ranking[0]["normalized_latency"],
                "workloads": {workload_key(w): results[workload_key(w)] for w in scope["workloads"]}}
    write_json(out / "selected.json", selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "select", "reference"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--workloads", type=Path, default=ROOT / "configs/multimodel432.json")
    parser.add_argument("--candidates", type=Path, default=ROOT / "configs/bifocal_original_candidates.json")
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--params", type=Path, default=ROOT / "configs/bifocal_reference.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("请沿用 PYTHONHASHSEED=0 固定 Bifocal ready 遍历顺序")
    if args.stage == "search":
        if args.baselines is None:
            parser.error("search 需要 --baselines")
        if not 0 <= args.shard < args.shards:
            parser.error("需要 0 <= shard < shards")
        search(load_scope(args.workloads, args.candidates, args.baselines), args.out,
               args.workers, args.shard, args.shards)
    elif args.stage == "reference":
        if not 0 <= args.shard < args.shards:
            parser.error("需要 0 <= shard < shards")
        reference(args.workloads, args.params, args.out, args.workers, args.shard, args.shards, args.limit)
    else:
        select(args.out, args.workers)


if __name__ == "__main__":
    main()
