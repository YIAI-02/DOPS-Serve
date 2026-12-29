"""真实多模型环境在未完成 episode 中保存并恢复，核对完整 PPO 状态。"""
import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch
from stable_baselines3 import PPO

from dops_sb3 import train as trainer
from dops_sb3.execution import QWEN3
from dops_sb3.slurm_resume import RequeueAtDeadline
from dops_sb3.verify_run import verify_run


@pytest.mark.parametrize("n_envs", [2, 64] if os.environ.get("DOPS_HPC_PREFLIGHT") else [2])
@pytest.mark.parametrize("variant", ["C8", "C10", "C22"])
def test_model_head_resume_matches_uninterrupted(tmp_path, monkeypatch, variant, n_envs):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy2(trainer.ROOT / "configs/system1_lut32.json", configs)
    config = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    # 本例一条轨迹只有两次决策。每路采奇数步，确保快照保留已完成 Prefill 的半条轨迹。
    rollout = 35 * n_envs
    config.update(n_steps=rollout, batch_size=5, n_epochs=1)
    trainer.write_json(configs / "ppo.json", config)
    workloads = [{"model_variant": model, "prefill_len": 64, "batch": 1, "decode_len": 5}
                 for model in QWEN3]
    trainer.write_json(configs / "workloads.json", {
        "train": workloads, "heldout": [], "serving": {"warm": True},
        "training_timesteps": {"C": 2 * rollout}, "periodic_evaluations": 2,
    })
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_END_TIME", "9999999999")
    args = SimpleNamespace(out=tmp_path / "full", variant=variant, seed=5, n_envs=n_envs,
                           ent_coef=None, reward_assignment="operator", reward_baseline="pd", model_heads=True,
                           workloads=configs / "workloads.json", fixed_baselines=None,
                           total_timesteps=None, smoke=False, slurm_resume=True,
                           continue_from=None, recover_checkpoint=None, final_only=True)
    trainer.train(args)
    full = PPO.load(args.out / "last_model.zip", device="cpu")
    assert (args.out / "resume_a/sampling.pkl").is_file()
    assert (args.out / "resume_b/sampling.pkl").is_file()
    assert not (args.out / "resume_next").exists()
    original_check = RequeueAtDeadline._check

    def stop_after_update(callback):
        if callback.num_timesteps == rollout:
            callback.deadline = 0
        return original_check(callback)

    monkeypatch.setattr(RequeueAtDeadline, "_check", stop_after_update)
    args.out = tmp_path / "resumed"
    with pytest.raises(SystemExit) as stopped:
        trainer.train(args)
    assert stopped.value.code == 75
    # 模拟已进入下一轮后节点故障，丢弃上次完整更新之后的部分记录。
    with (args.out / "train.monitor.csv").open("a") as handle:
        handle.write("incomplete\n")
    (args.out / "progress.csv").write_text("incomplete\n")
    (args.out / "eval/workloads.json").write_text("incomplete")
    monkeypatch.setattr(RequeueAtDeadline, "_check", original_check)
    trainer.train(args)
    verify_run(args.out, workers=min(n_envs, 3))
    resumed = PPO.load(args.out / "last_model.zip", device="cpu")
    assert resumed.num_timesteps == full.num_timesteps == 2 * rollout
    for name, actual in resumed.policy.state_dict().items():
        torch.testing.assert_close(actual, full.policy.state_dict()[name], rtol=0, atol=0)
    assert json.loads((args.out / "summary.json").read_text())["final"] == json.loads(
        (tmp_path / "full/summary.json").read_text())["final"]
