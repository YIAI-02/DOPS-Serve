"""验证固定实验矩阵、两种实际奖励、日志对齐与单环境原生恢复。"""
import csv
import json
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from dops_sb3 import train as trainer
from dops_sb3.env import PlacementEnv
from dops_sb3.execution import ROOT, make_evaluator, workload_key
from dops_sb3.qwen18b_factorial import loss_rows, matrix_rows
from dops_sb3.slurm_resume import RequeueAtDeadline
from dops_sb3.verify_run import verify_run


def test_matrix_and_budget_are_the_agreed_full_cross():
    rows = matrix_rows()
    assert len(rows) == len({r["out"] for r in rows}) == 72
    assert {r["n_envs"] for r in rows[:36]} == {1}
    assert {r["n_envs"] for r in rows[36:]} == {64}
    assert {(r["ent_coef"], r["n_envs"], r["method"], r["seed"]) for r in rows} == {
        (e, n, m, s) for e in (0.0, 0.2) for n in (1, 64)
        for m in ("A-online", "A-operator", "B-online", "B-operator", "C", "D") for s in range(3)}
    config = json.loads((ROOT / "configs/qwen18b144_factorial.json").read_text())
    assert {(w["prefill_len"], w["batch"], w["decode_len"]) for w in config["train"]} == {
        (p, b, d) for p in (64, 256, 512, 1024, 2048, 4096) for b in (1, 4, 8, 16)
        for d in (64, 256, 512, 1024, 2048, 4096)}
    assert all("model_variant" not in w for w in config["train"])
    assert config["training_timesteps"] == dict.fromkeys("ABCD", 1002240)
    assert config["periodic_evaluations"] == 15 and not config["heldout"]


@pytest.mark.parametrize("variant", ["A", "B"])
@pytest.mark.parametrize("assignment", ["online", "operator"])
@pytest.mark.parametrize("n_envs", [1, 2])
def test_actual_buffer_rewards_and_gae(variant, assignment, n_envs):
    evaluator = make_evaluator()
    workload = dict(prefill_len=64, batch=1, decode_len=4)
    baseline = trainer.baselines(evaluator, None, 0, 0, decode_length=4, max_refresh_interval=1)
    normalizations = {workload_key(workload): baseline["all_npu"]["latency_s"]}
    reward_normalizations = {workload_key(workload): baseline["prefill_npu_decode_pim"]["latency_s"]}

    def make_env():
        return PlacementEnv(evaluator, variant=variant, workloads=[workload], normalizations=normalizations,
                            reward_normalizations=reward_normalizations, max_refresh_interval=1)

    class Inspect(BaseCallback):
        def __init__(self):
            super().__init__()
            self.online, self.operator = [], []

        def _on_step(self):
            self.online.append(self.locals["rewards"].copy())
            infos = self.locals["infos"]
            if "operator_rewards" in infos[0]:
                self.operator.extend(np.asarray([info["operator_rewards"] for info in infos]).T)
            return True

        def _on_rollout_end(self):
            buffer = self.model.rollout_buffer
            online = np.asarray(self.online, dtype=np.float32)
            operator = np.asarray(self.operator, dtype=np.float32)
            np.testing.assert_allclose(online.reshape(-1, 9, n_envs).sum(axis=1),
                                       operator.reshape(-1, 9, n_envs).sum(axis=1), rtol=2e-6, atol=2e-6)
            expected = online if assignment == "online" else operator
            np.testing.assert_array_equal(buffer.rewards, expected)
            # 45 步完成一批，末步没有 bootstrap；手算 GAE 验证奖励已在计算前生效。
            returns = np.zeros_like(expected)
            advantage, next_value = np.zeros(n_envs), np.zeros(n_envs)
            for i in reversed(range(45)):
                advantage = expected[i] + next_value - buffer.values[i] + 0.95 * advantage
                returns[i] = advantage + buffer.values[i]
                next_value = buffer.values[i]
            np.testing.assert_allclose(buffer.returns, returns, rtol=2e-5, atol=2e-6)

    env = DummyVecEnv([make_env] * n_envs)
    model = PPO("MlpPolicy", env, seed=3, n_steps=45, batch_size=15, n_epochs=1, gamma=1)
    model.learn(45 * n_envs, callback=[Inspect(), trainer.LatencyCallback(assignment)])
    env.close()


@pytest.mark.parametrize("n_envs", [1, 64] if os.environ.get("DOPS_HPC_PREFLIGHT") else [1])
@pytest.mark.parametrize("variant,assignment", [("B", "online"), ("B", "operator"), ("C", "segment"), ("D", "segment")])
def test_native_resume_matches_uninterrupted(tmp_path, monkeypatch, variant, assignment, n_envs):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    shutil.copy2(trainer.ROOT / "configs/environment.json", config_dir)
    config = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    config.update(n_steps=36 * n_envs, batch_size=6, n_epochs=1)
    trainer.write_json(config_dir / "ppo.json", config)
    workloads = {"train": [dict(prefill_len=64, batch=1, decode_len=4)], "heldout": [],
                 "max_refresh_interval": 1, "training_timesteps": {variant: 72 * n_envs}, "periodic_evaluations": 2}
    trainer.write_json(config_dir / "workloads.json", workloads)
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_END_TIME", "9999999999")
    args = SimpleNamespace(out=tmp_path / "full", variant=variant, seed=5, n_envs=n_envs,
                           ent_coef=0.0, reward_assignment=assignment, reward_baseline="pd",
                           workloads=config_dir / "workloads.json", fixed_baselines=None,
                           total_timesteps=None, smoke=False, slurm_resume=True,
                           continue_from=None, recover_checkpoint=None, final_only=True)
    trainer.train(args)
    full = PPO.load(args.out / "last_model.zip", device="cpu")
    original_check = RequeueAtDeadline._check

    def stop_after_update(callback):
        if callback.num_timesteps == 36 * n_envs:
            callback.deadline = 0
        return original_check(callback)

    monkeypatch.setattr(RequeueAtDeadline, "_check", stop_after_update)
    args.out = tmp_path / "resumed"
    with pytest.raises(SystemExit) as stopped:
        trainer.train(args)
    assert stopped.value.code == 75
    if variant == "B":
        changed = SimpleNamespace(**vars(args))
        changed.reward_assignment = "operator" if assignment == "online" else "online"
        with pytest.raises(ValueError, match="Cannot change reward assignment"):
            trainer.train(changed)
    monkeypatch.setattr(RequeueAtDeadline, "_check", original_check)
    trainer.train(args)
    verify_run(args.out)
    summary = json.loads((args.out / "summary.json").read_text())
    assert summary["final_only"] and summary["best"] is None and summary["budget"] is None
    resumed = PPO.load(args.out / "last_model.zip", device="cpu")
    assert resumed.num_timesteps == full.num_timesteps == 72 * n_envs
    for actual, expected in zip(resumed.policy.parameters(), full.policy.parameters()):
        assert torch.equal(actual, expected)
    assert json.loads((args.out / "summary.json").read_text())["final"] == json.loads(
        (tmp_path / "full/summary.json").read_text())["final"]
    assert [p["update"] for p in loss_rows(args.out)] == [1, 2]


def test_loss_alignment_keeps_last_update_and_uses_component_means(tmp_path):
    trainer.write_json(tmp_path / "ppo_config.json",
                       dict(n_steps=36, n_envs=64, n_epochs=10, ent_coef=0.2, vf_coef=0.5))
    keys = ["train/n_updates", "time/total_timesteps", "train/loss", "train/policy_gradient_loss",
            "train/value_loss", "train/entropy_loss", "train/approx_kl", "train/clip_fraction",
            "train/explained_variance"]
    with (tmp_path / "progress.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerow(["", 2304, "", "", "", "", "", "", ""])
        writer.writerow([10, "", 9, 1, 4, -0.5, 0.01, 0.2, 0.5])
        writer.writerow([10, 4608, 9, 1, 4, -0.5, 0.01, 0.2, 0.5])
        writer.writerow([20, 4608, 8, 2, 2, -0.5, 0.02, 0.1, 0.6])
    rows = loss_rows(tmp_path)
    assert [p["steps"] for p in rows] == [2304, 4608]
    assert [p["loss_update_mean"] for p in rows] == pytest.approx([2.9, 2.9])
    assert [p["loss_native"] for p in rows] == [9, 8]


def test_benchmark_times_one_real_update_and_one_evaluation(tmp_path, monkeypatch):
    from dops_sb3 import qwen18b_factorial as factorial
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = json.loads((ROOT / "configs/ppo.json").read_text())
    config.update(n_steps=36, batch_size=6, n_epochs=1)
    trainer.write_json(config_dir / "ppo.json", config)
    workload = dict(prefill_len=64, batch=1, decode_len=4)
    spec = dict(train=[workload], heldout=[], max_refresh_interval=1)
    trainer.write_json(tmp_path / "workloads.json", spec)
    fixed = trainer.baselines(make_evaluator(), None, 0, 0, decode_length=4, max_refresh_interval=1)
    trainer.write_json(tmp_path / "baselines.json", {"baselines": {workload_key(workload): fixed}})
    monkeypatch.setattr(factorial, "ROOT", tmp_path)
    factorial.benchmark(tmp_path, 0)
    result = json.loads((tmp_path / "benchmarks/C_env1/benchmark.json").read_text())
    assert result["passed"] and result["actual_timesteps"] == 36 and result["training_epochs"] == 1
    assert result["rollout_and_update_s"] > 0 and result["evaluation_s"] > 0
    assert result["workloads"] == 1
