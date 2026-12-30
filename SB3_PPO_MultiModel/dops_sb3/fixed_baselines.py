"""在同一组 Fast 工况上并行回放全 NPU、全 PIM 和 PD。"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from .execution import HARDWARE, ROOT, ensure_new_output, environment_path, make_evaluator, model_shapes, workload_key
from .train import write_json
from .serving.env import prepare_workloads, serving_baselines, check_pipeline_baselines
from .serving.batch_queue import require_native


def _start_worker(environment, options):
    global evaluators, config_path, serving
    evaluators, config_path, serving = {}, environment, options


def _run(workload):
    name = workload["model_variant"]
    if name not in evaluators:
        evaluators[name] = make_evaluator(name, environment=config_path)
    return workload_key(workload), serving_baselines(evaluators[name], workload, serving)


def prepare(config, out, workers, hardware):
    out = ensure_new_output(out)
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(config.read_text())
    if hardware=="system2_scale":
        require_native(spec.get("serving"))
    prepare_workloads(spec)
    workloads = spec["train"] + spec["heldout"]
    for w in workloads:
        environment_path(hardware, w["model_variant"])
    environment = HARDWARE[hardware]
    ordered = sorted(workloads, key=lambda w: w["decode_len"], reverse=True)
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.serving.env"])
    with mp.get_context("forkserver").Pool(
        workers, initializer=_start_worker, initargs=(environment, spec["serving"])
    ) as pool:
        results = {}
        for key, values in pool.imap_unordered(_run, ordered):
            results[key] = values
            print(f"{len(results)}/{len(workloads)} {key}", flush=True)
    check_pipeline_baselines(results, spec["serving"])
    write_json(out, {"environment": json.loads((ROOT / environment).read_text()),
                     "serving": spec["serving"],
                     "model_shapes": model_shapes(workloads),
                     "workloads": workloads, "max_refresh_interval": spec.get("max_refresh_interval"),
                     "baselines": {workload_key(w): results[workload_key(w)] for w in workloads}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--hardware", choices=HARDWARE, required=True)
    args = parser.parse_args()
    prepare(args.config, args.out, args.workers, args.hardware)
