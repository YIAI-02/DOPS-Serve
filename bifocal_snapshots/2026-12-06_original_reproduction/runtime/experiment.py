"""Reproduce the frozen original Bifocal grid and arrival inputs without PPO comparison."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

from reference import profile, read, run_native, save, save_plan, write_csv
from dops_sb3.bifocal_search import verify_replay
from dops_sb3.execution import full_replay, make_evaluator, segment_count, workload_key


def smoke(base, contract):
    expected = read(base / "historical_bifocal_ms.json")
    pd = read(base / "onehot_pd_seconds.json")
    shapes = read(base / "arrival/shapes.json")
    checks = []
    for model, params in contract["params_by_model"].items():
        w = dict(model_variant=model, prefill_len=64, batch=1, decode_len=64)
        result = run_native(params, w, w["decode_len"])
        key = workload_key(w)
        replayed = verify_replay(result)
        assert abs(result["total_ms"] - expected[key]) <= 1e-9
        actions = [[0] * 9] + [[1] * 9] * (segment_count(64, 256) - 1)
        actual_pd = full_replay(make_evaluator(model), actions, 64, 1, 64, 256).now
        assert abs(actual_pd - pd[key]) <= 1e-12
        save_plan(base / "smoke" / f"{key}.json.gz", result)
        s = min((s for s in shapes if s["workload"]["model_variant"] == model),
                key=lambda s: (s["workload"]["decode_len"], s["workload"]["prefill_len"]))
        arrival = run_native(params, s["workload"], 4096)
        arrival_replayed = verify_replay(arrival)
        save_plan(base / "smoke" / f"{s['key']}.json.gz", arrival)
        checks.append(dict(model=model, total_ms=result["total_ms"], replayed_ms=replayed,
                           pd_error_s=actual_pd-pd[key], arrival=s["key"],
                           arrival_replayed_ms=arrival_replayed))
    save(base / "receipts/smoke.json", dict(complete=True, checks=checks,
         python=sys.version, platform=platform.platform(), completed_at=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(checks), flush=True)


def aggregate(base, contract):
    from dops_sb3 import arrival_generalization as evaluation
    grid = [read(p) for p in (base / "grid/results").glob("*.json")]
    arrival = [read(p) for p in (base / "arrival/results").glob("qwen_*.json")]
    assert len(grid) == 432 and len(arrival) == 10605
    assert all(r["verified_replay"] for r in grid + arrival)
    expected = read(base / "historical_bifocal_ms.json")
    grid_error = max(abs(r["total_ms"] - expected[r["workload"]]) for r in grid)
    assert grid_error <= 1e-9
    save(base / "arrival/profiles/bifocal_original/complete.json",
         dict(method="bifocal_original", shapes=10605, completed_at=datetime.now(timezone.utc).isoformat()))
    evaluation.aggregate(base / "arrival")
    fields = ["workload", "model_variant", "prompt_length", "batch", "decode_length",
              "total_ms", "prefill_ms", "decode_ms", "first_decode_ms", "ttft_ms",
              "refresh_interval", "reserved_decode_tokens", "score_decode_budget",
              "plan_count", "verified_replay", "wall_s", "replay_wall_s"]
    write_csv(base / "grid/metrics.csv", [{k:r[k] for k in fields} for r in sorted(grid,key=lambda r:r["workload"])])
    write_csv(base / "arrival/shape_metrics.csv", [{k:r[k] for k in fields} for r in sorted(arrival,key=lambda r:r["workload"])])
    save(base / "receipts/validation.json", dict(complete=True, grid=432, arrival_shapes=10605,
         arrival_scenarios=174, verified_plans=11037, historical_grid_max_error_ms=grid_error,
         ppo_comparison=False, simulation_only=True, completed_at=datetime.now(timezone.utc).isoformat()))
    (base / "arrival/report/README.md").write_text(
        "# 原版 Bifocal：174 场景复现\n\n"
        "固定备份参数，复用 174 个冻结场景、10,605 个批次形状与 PD 参考曲线。"
        "未评估或比较 PPO。KV 按实际批次最大输出长度预留，评分预算 4096，"
        "刷新间隔 min(256, ceil(actual_decode_length/16))。全部计划独立逐 token 回放。\n\n"
        "[场景指标](metrics.csv) · [窗口指标](window_metrics.csv) · [形状指标](../shape_metrics.csv)\n\n"
        "这是解析模拟，沿用旧评估的已知长度假设，不含 CPU 规划开销。\n")


if __name__ == "__main__":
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
