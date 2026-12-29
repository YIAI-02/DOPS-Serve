from argparse import Namespace
import json
import shutil

import pytest
import torch
from stable_baselines3 import PPO

from dops_sb3 import train as trainer
from dops_sb3.verify_run import verify_run


@pytest.mark.parametrize("variant", ["C8", "C22"])
def test_completed_final_continues_optimizer_and_history(tmp_path, monkeypatch, variant):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy(trainer.ROOT / "configs/system1_lut32.json", configs)
    config = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    config.update(n_steps=36, batch_size=6, n_epochs=1)
    trainer.write_json(configs / "ppo.json", config)
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    workloads = configs / "workloads.json"
    settings = {"serving": {"warm": True}, "heldout": [],
                "train": [{"model_variant": "qwen3-4b", "prefill_len": 64, "batch": 1, "decode_len": 1},
                          {"model_variant": "qwen3-14b", "prefill_len": 128, "batch": 4, "decode_len": 2}],
                "training_timesteps": {"C": 72}, "periodic_evaluations": 2}
    trainer.write_json(workloads, settings)
    source = tmp_path / "source"
    args = Namespace(variant=variant, seed=1, n_envs=2, out=source, model_heads=True, reward_baseline="pd",
                     workloads=workloads, ent_coef=None, total_timesteps=None,
                     smoke=False, fixed_baselines=None, continue_from=None)
    trainer.train(args)
    original_summary = json.loads((source / "summary.json").read_text())
    original = PPO.load(source / "last_model.zip", device="cpu")
    weights = original.policy.state_dict()
    optimizer = original.policy.optimizer.state_dict()
    native_learn = PPO.learn
    checked = []
    expected_steps, expected_epochs = 72, 2

    def inspect_continuation(model, *positional, **kwargs):
        assert model.num_timesteps == expected_steps and model._n_updates == expected_epochs
        assert kwargs["reset_num_timesteps"] is False
        assert kwargs["total_timesteps"] == 72
        assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in weights.items())
        restored = model.policy.optimizer.state_dict()
        assert restored["param_groups"] == optimizer["param_groups"]
        assert restored["state"].keys() == optimizer["state"].keys()
        for key, values in optimizer["state"].items():
            for name, value in values.items():
                actual = restored["state"][key][name]
                assert torch.equal(actual, value) if torch.is_tensor(value) else actual == value
        checked.append(True)
        return native_learn(model, *positional, **kwargs)

    monkeypatch.setattr(PPO, "learn", inspect_continuation)
    settings.update(training_timesteps={"C": 144}, periodic_evaluations=4)
    trainer.write_json(workloads, settings)
    args.continue_from, args.out = source, tmp_path / "continued"
    trainer.train(args)
    verify_run(args.out, workers=2)
    result = json.loads((args.out / "summary.json").read_text())
    assert checked == [True]
    assert result["actual_timesteps"] == 144 and result["training_epochs"] == 4
    assert result["optimizer_steps"] == 24
    assert result["complete_episodes"] > original_summary["complete_episodes"]
    final_weights = PPO.load(args.out / "last_model.zip").policy.state_dict()
    assert any(not torch.equal(v, final_weights[k]) for k, v in weights.items())
    assert json.loads((source / "summary.json").read_text()) == original_summary
    assert json.loads((args.out / "continuation.json").read_text())["unfinished_batches_restarted"] == 2

    second_source = args.out
    second_summary = (second_source / "summary.json").read_bytes()
    second_model = PPO.load(second_source / "last_model.zip", device="cpu")
    weights = second_model.policy.state_dict()
    optimizer = second_model.policy.optimizer.state_dict()
    expected_steps, expected_epochs = 144, 4
    args.total_timesteps = 216
    args.continue_from, args.out = second_source, tmp_path / "continued_again"
    trainer.train(args)
    verify_run(args.out, workers=2)
    result = json.loads((args.out / "summary.json").read_text())
    assert checked == [True, True]
    assert result["actual_timesteps"] == 216 and result["training_epochs"] == 6
    assert result["optimizer_steps"] == 36
    assert (second_source / "summary.json").read_bytes() == second_summary
    continuation = json.loads((args.out / "continuation.json").read_text())
    assert continuation["source_timesteps"] == 144
    assert continuation["source_training_epochs"] == 4
    assert continuation["target_timesteps"] == 216
