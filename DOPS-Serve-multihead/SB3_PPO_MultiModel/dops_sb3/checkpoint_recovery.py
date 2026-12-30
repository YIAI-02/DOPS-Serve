"""从周期模型恢复到新目录；采样状态丢失时明确重新初始化采样。"""
import csv
import json
import shutil

import numpy as np
from stable_baselines3 import PPO


def prepare_checkpoint_recovery(checkpoint, out):
    source = checkpoint.parent.parent
    model = PPO.load(checkpoint, device="cpu")
    sampled = model.num_timesteps
    rollout = model.n_steps * model.n_envs
    # 周期 checkpoint 在本轮 PPO 更新前保存，不能把未更新的 rollout 计入恢复预算。
    assert model._n_updates % model.n_epochs == 0
    committed = model._n_updates // model.n_epochs * rollout
    assert 0 <= sampled - committed <= rollout
    experiment = json.loads((source / "experiment.json").read_text())
    lengths = set(experiment["episode_steps_by_workload"].values())
    if len(lengths) != 1:
        raise ValueError("Checkpoint recovery requires equal-length synchronous episodes")
    episode_steps = lengths.pop()
    completed = committed // model.n_envs // episode_steps * model.n_envs
    shutil.copytree(source, out, ignore=shutil.ignore_patterns(
        "events.out.tfevents.*", "resume_*", "summary.json", "last_model.zip", "figures", "best"))
    with (out / "progress.csv").open() as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    stop = max((i + 1 for i, row in enumerate(rows)
                if row.get("time/total_timesteps") and int(row["time/total_timesteps"]) <= committed), default=0)
    rows = rows[:stop]
    wall = max((float(row["time/time_elapsed"]) for row in rows if row.get("time/time_elapsed")), default=0)
    with (out / "progress.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (out / "train.monitor.csv").open() as handle:
        header = handle.readline()
        reader = csv.DictReader(handle)
        fields, episodes = reader.fieldnames, list(reader)
    assert len(episodes) >= completed
    assert all(int(row["l"]) == episode_steps for row in episodes[:completed])
    with (out / "train.monitor.csv").open("w", newline="") as handle:
        handle.write(header)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(episodes[:completed])
    history = [row for row in json.loads((out / "eval/workloads.json").read_text())
               if row["timesteps"] <= committed]
    (out / "eval/workloads.json").write_text(json.dumps(history, indent=2) + "\n")
    np.savez(out / "eval/evaluations.npz", timesteps=[row["timesteps"] for row in history],
             results=[[v["reward"] for v in row["workloads"].values()] for row in history],
             latencies_s=[[v["latency_s"] for v in row["workloads"].values()] for row in history],
             workload_ids=list(history[0]["workloads"]) if history else [])
    for path in (out / "checkpoints").glob("ppo_*_steps.zip"):
        if int(path.stem.split("_")[1]) > committed:
            path.unlink()
    (out / "best").mkdir()
    if history:
        best = max(history, key=lambda row: row["reward"])
        shutil.copy2(out / "checkpoints" / f"ppo_{best['timesteps']}_steps.zip", out / "best/best_model.zip")
    model.num_timesteps = committed
    model.save(out / "recovery_model")
    proof = {"source": str(source), "checkpoint": str(checkpoint), "checkpoint_timesteps": sampled,
             "committed_timesteps": committed, "training_epochs": model._n_updates,
             "discarded_unupdated_steps": sampled - committed, "complete_episodes": completed,
             "discarded_partial_episode_steps": committed - completed * episode_steps,
             "optimizer_preserved": True, "sampler_reinitialized": True,
             "history_wall_s": wall}
    (out / "recovery.json").write_text(json.dumps(proof, indent=2) + "\n")
    return {"actual_timesteps": committed, "complete_episodes": completed, "training_wall_s": wall}
