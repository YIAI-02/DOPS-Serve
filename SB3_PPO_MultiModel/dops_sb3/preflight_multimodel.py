"""检查三模型的最大工况容量边界及 Bifocal 独立回放，不执行正式训练。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .bifocal_search import run_trial, verify_replay
from .env import PlacementEnv
from .execution import ROOT, ensure_new_output, refresh_stride, workload_key
from .train import write_json


def preflight(out, include_bifocal=True):
    out = ensure_new_output(out)
    out.mkdir(parents=True, exist_ok=True)
    workloads = [{"model_variant": model, "prefill_len": 4096, "batch": 16, "decode_len": 4096}
                 for model in ("1.8b", "7b", "14b")]
    env = PlacementEnv(variant="D", workloads=workloads,
                       normalizations={workload_key(w): 1.0 for w in workloads}, max_refresh_interval=1)
    capacity = []
    for workload in workloads:
        for device in (0, 1):
            start = time.perf_counter()
            env.reset(options={"workload": workload})
            for _ in range(2):
                obs, _, done, _, info = env.step(np.full(9, device, dtype=int))
                assert np.isfinite(obs).all() and env.observation_space.contains(obs)
            assert not done and info["decode_completed"] == 1
            capacity.append({**workload, "main_operator_device": "NPU" if device == 0 else "PIM",
                             "checked_scope": "cold prefill plus one decode token, with full KV reservation",
                             "kv_bytes_by_pim": env.snapshot.scheduler.label.kv_bytes_by_pim,
                             "cache_fractions": obs[1:15].tolist(),
                             "partial_simulated_s": info["simulated_time_s"],
                             "host_wall_s": time.perf_counter() - start})
    candidates = json.loads((ROOT / "configs/bifocal_original_candidates.json").read_text())
    replays = []
    for model in (("1.8b", "7b", "14b") if include_bifocal else ()):
        result = run_trial(candidates["original_backup"], 0, save_plans=True, save_profiles=False,
                           model_variant=model, prompt_length=64, batch=1, decode_length=4,
                           refresh_interval=refresh_stride(4, 256),
                           max_refresh_interval=256)
        replays.append({"model_variant": model, "latency_ms": verify_replay(result),
                        "verified_replay": True, "host_wall_s": result["wall_s"]})
    report = {"capacity_checks": capacity, "bifocal_replays": replays,
              "evidence": "CPU analytical simulator; no full 4096-token rollout, formal training, or physical-device validation"}
    write_json(out / "boundary_and_replay.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--skip-bifocal", action="store_true")
    args = parser.parse_args()
    print(json.dumps(preflight(args.out, include_bifocal=not args.skip_bifocal), ensure_ascii=False, indent=2))
