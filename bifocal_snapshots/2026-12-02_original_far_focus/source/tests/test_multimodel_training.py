"""两路采样的真实 PPO 小预算训练与原生模型重载，不评价调度性能。"""
from argparse import Namespace
import json
import shutil

import pytest

from dops_sb3 import train as trainer
from dops_sb3.verify_run import verify_run


@pytest.mark.parametrize("variant", list("ABCD"))
def test_joint_training_updates_and_reloads_all_models(tmp_path, monkeypatch, variant):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy2(trainer.ROOT / "configs/environment.json", configs)
    ppo = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    ppo.update(n_steps=36, batch_size=6, n_epochs=1)
    trainer.write_json(configs / "ppo.json", ppo)
    workloads = [{"model_variant": name, "prefill_len": 64, "batch": 1, "decode_len": 1}
                 for name in ("1.8b", "7b", "14b")]
    spec = {"train": workloads, "heldout": [], "max_refresh_interval": 256,
            "training_timesteps": {variant: 72}, "periodic_evaluations": 2}
    trainer.write_json(configs / "workloads.json", spec)
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    out = tmp_path / "run"
    trainer.train(Namespace(out=out, variant=variant, seed=0, n_envs=2,
                            workloads=configs / "workloads.json", fixed_baselines=None,
                            smoke=False, ent_coef=None, total_timesteps=None,
                            slurm_resume=False, continue_from=None))
    verify_run(out, workers=2)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["actual_timesteps"] == 72
    assert set(summary["final"]["by_model"]) == {"1.8b", "7b", "14b"}
    assert summary["complete_episodes"] > 0
    assert sum(summary["model_episode_counts"].values()) == summary["complete_episodes"]
