"""两路采样的真实 PPO 小预算训练与原生模型重载，不评价调度性能。"""
from argparse import Namespace
import json
import shutil

import pytest

from dops_sb3 import train as trainer
from dops_sb3.verify_run import verify_run


@pytest.mark.parametrize("variant", list("ABCD"))
@pytest.mark.parametrize("reward_baseline", ["all_npu", "pd"])
@pytest.mark.parametrize("model_heads", [False, True])
def test_joint_training_updates_and_reloads_all_models(tmp_path, monkeypatch, variant, reward_baseline, model_heads):
    if model_heads and reward_baseline != "pd":
        pytest.skip("多头实验固定使用 PD 奖励")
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
                            slurm_resume=False, continue_from=None, reward_baseline=reward_baseline,
                            model_heads=model_heads))
    verify_run(out, workers=2)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["actual_timesteps"] == 72
    assert summary["model_heads"] == model_heads
    if model_heads:
        assert summary["timeline_baseline"] == "pd"
        assert summary["policy_parameters"] == {"A": 11337, "B": 12361, "C": 11550, "D": 12702}[variant]
        normalization = json.loads((out / "normalization.json").read_text())
        assert normalization["timeline_C_by_workload_s"] == normalization["reward_C_by_workload_s"]
    assert set(summary["final"]["by_model"]) == {"1.8b", "7b", "14b"}
    assert summary["complete_episodes"] > 0
    assert sum(summary["model_episode_counts"].values()) == summary["complete_episodes"]
    baseline = json.loads((out / "baselines.json").read_text())
    reward_key = "prefill_npu_decode_pim" if reward_baseline == "pd" else "all_npu"
    for key, result in summary["final"]["workloads"].items():
        assert summary["normalization_by_workload_s"][key] == baseline[key]["all_npu"]["latency_s"]
        assert result["reward"] == pytest.approx(-result["latency_s"] / baseline[key][reward_key]["latency_s"])
    if reward_baseline == "pd":
        message = "requires PD" if model_heads else "Cannot change reward baseline"
        with pytest.raises(ValueError, match=message):
            trainer.train(Namespace(out=tmp_path / "invalid_continuation", variant=variant,
                                    continue_from=out, reward_baseline="all_npu", model_heads=model_heads))
