"""在同一 Slurm 计算节点并行生成可由各模型共享的固定策略基线。"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from .execution import ROOT, HARDWARE, environment_path, ensure_new_output, make_evaluator, model_shapes, workload_key
from .train import baselines, write_json
from .serving.env import prepare_workloads, serving_baselines


def _start_worker(cap, environment, options=None):
    global evaluators, refresh_cap, config_path, serving
    serving = options
    config_path = environment
    evaluators, refresh_cap = {}, cap


def _run(workload):
    name = workload.get("model_variant")
    if name not in evaluators:
        evaluators[name] = make_evaluator(name, environment=config_path)
    if serving is not None:
        return workload_key(workload), serving_baselines(evaluators[name], workload, serving)
    result = baselines(evaluators[name], None, 0, 0, workload["prefill_len"], workload["batch"],
                       workload["decode_len"], refresh_cap)
    return workload_key(workload), result


def prepare(config, out, workers, hardware=None):
    out = ensure_new_output(out)
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(config.read_text())
    prepare_workloads(spec)
    workloads = spec["train"] + spec["heldout"]
    environment = environment_path(hardware, workloads[0].get("model_variant"))
    ordered = sorted(workloads, key=lambda w: w["decode_len"], reverse=True)
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
    with mp.get_context("forkserver").Pool(workers, initializer=_start_worker,
                                            initargs=(spec.get("max_refresh_interval"), environment, spec.get("serving"))) as pool:
        results = {}
        for key, values in pool.imap_unordered(_run, ordered):
            results[key] = values
            print(f"{len(results)}/{len(workloads)} {key}", flush=True)
    write_json(out, {"environment": json.loads((ROOT / environment).read_text()),
                     **({"serving": spec["serving"]} if "serving" in spec else {}),
                     "model_shapes": model_shapes(workloads),
                     "workloads": workloads, "max_refresh_interval": spec.get("max_refresh_interval"),
                     "baselines": {workload_key(w): results[workload_key(w)] for w in workloads}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--hardware", choices=HARDWARE)
    args = parser.parse_args()
    prepare(args.config, args.out, args.workers, args.hardware)
