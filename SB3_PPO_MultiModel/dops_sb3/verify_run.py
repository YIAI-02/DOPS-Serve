"""验收真实 SB3 输出：有限 loss、参数更新、模型重载和日志/图表落盘。"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import torch
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .env import PlacementEnv
from .serving.env import MIXED_RULE, STATE_FIELDS, ServingEnv, decode_group_indices, check_pipeline_baselines
from .execution import ROOT, model_shapes, workload_key
from .train import evaluate_policy, evaluate_workloads, placement_env, write_json


def check_sampling(monitor, grid, experiment, n, smoke):
    # 异长轨迹会交错完成，最后一轮也可能只有部分环境完成。
    expected = {}
    next_episode = Counter()
    for i, row in enumerate(monitor):
        rank = int(row.get("env_rank", i % n))
        episode = int(row.get("local_episode", i // n))
        assert 0 <= rank < n and episode == next_episode[rank]
        next_episode[rank] += 1
        if episode not in expected:
            ids = decode_group_indices(grid, experiment["seed"], episode, n, experiment["sampling"])
            if not smoke:
                assert len(set(ids)) == n
            expected[episode] = [workload_key(grid[j]) for j in ids]
        assert row["workload"] == expected[episode][rank]


def verify_run(out, workers=1):
    summary = json.loads((out / "summary.json").read_text())
    experiment = json.loads((out / "experiment.json").read_text())
    if "serving" in experiment and experiment.get("decision_unit") != ServingEnv.decision_unit:
        raise ValueError("Use the original per-forward environment to verify this run")
    if "serving" in experiment:
        assert experiment["decode_interval"] == ServingEnv.interval_rule
        assert experiment["timeline_baseline"] == "pd"
        assert experiment["state_fields"] == list(STATE_FIELDS[experiment["variant"]])
        if experiment.get("mixed_refresh"):
            assert experiment["mixed_rule"] == MIXED_RULE
    environment = experiment["environment"]
    if json.loads((ROOT / environment).read_text()) != json.loads((out / "environment_config.json").read_text()):
        raise ValueError("Saved environment differs from the current hardware or timing configuration")
    record_token_times = experiment.get("record_token_times", False)
    with (out / "progress.csv").open() as f:
        rows = list(csv.DictReader(f))
    for key in ("train/loss", "train/policy_gradient_loss", "train/value_loss", "train/approx_kl"):
        values = [float(r[key]) for r in rows if r.get(key)]
        assert values and all(math.isfinite(v) for v in values), key
    events = EventAccumulator(str(out)).Reload()
    assert "train/value_loss" in events.Tags()["scalars"]
    assert "eval/mean_reward" in events.Tags()["scalars"]
    initial = PPO.load(out / "initial_model.zip", device="cpu")
    final = PPO.load(out / "last_model.zip", device="cpu")
    assert any(not torch.equal(before, after)
               for before, after in zip(initial.policy.parameters(), final.policy.parameters()))
    workload_path = out / "workloads.json"
    workloads = json.loads(workload_path.read_text()) if workload_path.exists() else None
    if workloads:
        if "model_variant" in workloads["train"][0]:
            assert json.loads((out / "model_shapes.json").read_text()) == model_shapes(workloads["train"] + workloads["heldout"])
            assert sum(summary["model_episode_counts"].values()) == summary["complete_episodes"]
        assert experiment.get("serving") == workloads.get("serving")
        if workloads.get("serving") is not None:
            assert experiment["method"] == "RLPlace"
            saved = json.loads((out/"baselines.json").read_text())
            check_pipeline_baselines(saved, workloads["serving"])
            assert summary["reward_normalization_by_workload_s"] == summary["normalization_by_workload_s"]
            for key, rates in saved.items():
                assert summary["reward_normalization_by_workload_s"][key] == rates["prefill_npu_decode_pim"]["latency_s"]
        env = placement_env(environment=environment, variant=summary["variant"], serving=workloads.get("serving"),
                           mixed_refresh=experiment.get("mixed_refresh", False),
                           workloads=workloads["train"] + workloads["heldout"],
                           normalizations=summary["normalization_by_workload_s"],
                           reward_normalizations=summary.get("reward_normalization_by_workload_s"),
                           max_refresh_interval=workloads.get("max_refresh_interval"),
                           record_token_times=record_token_times,
                           model_heads=experiment.get("model_heads", False))
    else:
        env = PlacementEnv(environment=environment, normalization_s=summary["normalization_s"], variant=summary.get("variant", "A"),
                           record_token_times=record_token_times)

    def assess(model):
        return (evaluate_workloads(model, env, workloads["train"], workers) if workloads else
                evaluate_policy(model, env))

    restored = assess(final)
    assert restored == summary["final"]
    assert (out / "figures/reward_latency.png").stat().st_size > 0
    assert (out / "figures/loss.png").stat().st_size > 0
    assert (out / "best/best_model.zip").is_file()
    assert list((out / "checkpoints").glob("*.zip"))
    budget_step = summary.get("budget_checkpoint_step", summary["requested_timesteps"])
    for name, path in (("best", out / "best/best_model.zip"),
                       ("budget", out / "checkpoints" / f"ppo_{budget_step}_steps.zip")):
        if summary.get(name) is not None:
            assert assess(PPO.load(path, device="cpu")) == summary[name]
    if workloads:
        if workloads["heldout"]:
            assert evaluate_workloads(final, env, workloads["heldout"], workers) == summary["generalization"]
        assert sum(summary["workload_counts"].values()) == summary["complete_episodes"]
        if "decode_len" in workloads["train"][0]:
            experiment = json.loads((out / "experiment.json").read_text())
            with (out / "train.monitor.csv").open() as handle:
                monitor = list(csv.DictReader(line for line in handle if not line.startswith("#")))
            counts = Counter(r["workload"] for r in monitor)
            assert all(counts[key] == count for key, count in summary["workload_counts"].items())
            if "serving" in experiment:
                assert all(0 < int(r["l"]) == int(r["prefill_decisions"]) + int(r["decode_decisions"])
                           <= int(r["forwards"]) for r in monitor)
                if experiment["sampling"] in ("decode", "cost"):
                    n = final.n_envs
                    check_sampling(monitor, workloads["train"], experiment, n, summary["smoke"])
                if experiment.get("mixed_refresh"):
                    for row in monitor + list(restored["workloads"].values()):
                        assert 0 <= int(row["mixed_decisions"]) <= int(row["prefill_decisions"])
                        assert 0 <= int(row["max_mixed_reuse"]) <= MIXED_RULE["max_forwards"]
                        if not int(row["composition_retries"]):
                            assert int(row["mixed_decisions"]) <= int(row["mixed_forwards"]) <= (
                                MIXED_RULE["max_forwards"] * int(row["mixed_decisions"]))
                for row in restored["workloads"].values():
                    assert len(row["actions"]) == 9 * (row["prefill_decisions"] + row["decode_decisions"])
                    if "scheduled_batches" in row:
                        batches = row["scheduled_batches"]
                        assert 9 * len(batches) == len(row["actions"])
                        assert sum(p > 0 and d > 0 for p, d in batches) == row["mixed_decisions"]
                        assert batches.count([128, 1]) == row["mixed_128_1_decisions"]
                        assert len(row["batch_retries"]) == row["composition_retries"]
                assert sum(int(r["batch"]) for r in monitor) == summary["complete_requests"]
            else:
                lengths = experiment["episode_steps_by_workload"]
                assert all(int(r["l"]) == lengths[r["workload"]] for r in monitor)
            assert sum(int(r["l"]) for r in monitor) + summary["unfinished_steps"] == final.num_timesteps
            history = json.loads((out / "eval/workloads.json").read_text())
            period = experiment["evaluation_interval_steps"]
            n_envs = final.n_envs
            expected = [((t + n_envs - 1) // n_envs) * n_envs for t in range(period, final.num_timesteps + 1, period)]
            assert [r["timesteps"] for r in history] == expected
            assert all(r["workloads"].keys() == restored["workloads"].keys() for r in history)
    env.close()
    verification = {"verified": True, "actual_timesteps": final.num_timesteps,
                    "env_steps_per_s": summary["env_steps_per_s"],
                    "final_reward": restored["reward"], "smoke": summary["smoke"]}
    write_json(out / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    verify_run(args.run, args.workers)
