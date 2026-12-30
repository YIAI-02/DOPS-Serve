"""真实多模型环境在未完成 episode 中保存并恢复，核对完整 PPO 状态。"""
import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch
from stable_baselines3 import PPO

from dops_sb3 import train as trainer
from dops_sb3.execution import MODEL_VARIANTS
from dops_sb3.slurm_resume import RequeueAtDeadline
from dops_sb3.verify_run import verify_run


@pytest.mark.parametrize("n_envs", [2, 64] if os.environ.get("DOPS_HPC_PREFLIGHT") else [2])
@pytest.mark.parametrize("variant", ["B", "C"])
def test_model_head_resume_matches_uninterrupted(tmp_path, monkeypatch, variant, n_envs):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy2(trainer.ROOT / "configs/environment.json", configs)
    config = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    config.update(n_steps=36 * n_envs, batch_size=6, n_epochs=1)
    trainer.write_json(configs / "ppo.json", config)
    workloads = [{"model_variant": model, "prefill_len": 64, "batch": 1, "decode_len": 4}
                 for model in MODEL_VARIANTS]
    trainer.write_json(configs / "workloads.json", {
        "train": workloads, "heldout": [], "max_refresh_interval": 1,
        "training_timesteps": {variant: 72 * n_envs}, "periodic_evaluations": 2,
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
    monkeypatch.setattr(RequeueAtDeadline, "_check", original_check)
    trainer.train(args)
    verify_run(args.out, workers=min(n_envs, 3))
    resumed = PPO.load(args.out / "last_model.zip", device="cpu")
    assert resumed.num_timesteps == full.num_timesteps == 72 * n_envs
    for name, actual in resumed.policy.state_dict().items():
        torch.testing.assert_close(actual, full.policy.state_dict()[name], rtol=0, atol=0)
    assert json.loads((args.out / "summary.json").read_text())["final"] == json.loads(
        (tmp_path / "full/summary.json").read_text())["final"]
