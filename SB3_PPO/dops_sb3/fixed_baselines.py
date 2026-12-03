"""在同一 Slurm 计算节点并行生成可由各模型共享的固定策略基线。"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from .execution import ROOT, make_evaluator, workload_key
from .train import baselines, write_json


def _start_worker(cap):
    global evaluator, refresh_cap
    evaluator, refresh_cap = make_evaluator(), cap


def _run(workload):
    result = baselines(evaluator, None, 0, 0, workload["prefill_len"], workload["batch"],
                       workload["decode_len"], refresh_cap)
    return workload_key(workload), result


def prepare(config, out, workers):
    spec = json.loads(config.read_text())
    workloads = spec["train"] + spec["heldout"]
    ordered = sorted(workloads, key=lambda w: w["decode_len"], reverse=True)
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
    with mp.get_context("forkserver").Pool(workers, initializer=_start_worker,
                                            initargs=(spec.get("max_refresh_interval"),)) as pool:
        results = {}
        for key, values in pool.imap_unordered(_run, ordered):
            results[key] = values
            print(f"{len(results)}/{len(workloads)} {key}", flush=True)
    write_json(out, {"environment": json.loads((ROOT / "configs/environment.json").read_text()),
                     "workloads": workloads, "max_refresh_interval": spec.get("max_refresh_interval"),
                     "baselines": {workload_key(w): results[workload_key(w)] for w in workloads}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    prepare(args.config, args.out, args.workers)
