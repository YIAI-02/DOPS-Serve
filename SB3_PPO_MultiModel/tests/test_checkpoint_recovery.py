"""节点故障后从周期 checkpoint 恢复，保留已完成的优化器更新。"""
from argparse import Namespace
import json
import shutil

import torch
from stable_baselines3 import PPO

from dops_sb3 import train as trainer
from dops_sb3.verify_run import verify_run


def test_interrupted_checkpoint_resumes_completed_updates_in_new_directory(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    shutil.copy2(trainer.ROOT / "configs/environment.json", configs)
    ppo = json.loads((trainer.ROOT / "configs/ppo.json").read_text())
    ppo.update(n_steps=36, batch_size=6, n_epochs=1)
    trainer.write_json(configs / "ppo.json", ppo)
    workloads = [{"model_variant": name, "prefill_len": 64, "batch": 1, "decode_len": 16}
                 for name in ("1.8b", "7b", "14b")]
    trainer.write_json(configs / "workloads.json", {
        "train": workloads, "heldout": [], "max_refresh_interval": 256,
        "training_timesteps": {"C": 108}, "periodic_evaluations": 3,
    })
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    evaluate = trainer.evaluate_workloads
    monkeypatch.setattr(trainer, "evaluate_workloads", lambda model, env, workloads, workers=1:
                        evaluate(model, env, workloads, workers=1))
    source = tmp_path / "interrupted"
    args = Namespace(out=source, variant="C", seed=0, n_envs=2,
                     workloads=configs / "workloads.json", fixed_baselines=None,
                     smoke=False, ent_coef=None, total_timesteps=None,
                     slurm_resume=False, continue_from=None, recover_checkpoint=None)
    trainer.train(args)
    (source / "summary.json").unlink()
    (source / "last_model.zip").unlink()
    checkpoint = source / "checkpoints/ppo_72_steps.zip"
    saved = PPO.load(checkpoint, device="cpu")
    assert saved.num_timesteps == 72 and saved._n_updates == 1
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    weights = saved.policy.state_dict()
    optimizer = saved.policy.optimizer.state_dict()
    learn = PPO.learn
    inspected = []

    def inspect(model, *positional, **kwargs):
        assert model.num_timesteps == 36 and model._n_updates == 1
        assert kwargs["reset_num_timesteps"] is False
        assert kwargs["total_timesteps"] == 72
        assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in weights.items())
        actual = model.policy.optimizer.state_dict()
        assert actual["param_groups"] == optimizer["param_groups"]
        for key, values in optimizer["state"].items():
            for name, value in values.items():
                got = actual["state"][key][name]
                assert torch.equal(value, got) if torch.is_tensor(value) else value == got
        inspected.append(True)
        return learn(model, *positional, **kwargs)

    monkeypatch.setattr(PPO, "learn", inspect)
    args.out = tmp_path / "recovered"
    args.recover_checkpoint = checkpoint
    trainer.train(args)
    verify_run(args.out, workers=1)
    summary = json.loads((args.out / "summary.json").read_text())
    recovery = json.loads((args.out / "recovery.json").read_text())
    assert inspected == [True]
    assert summary["actual_timesteps"] == 108 and summary["training_epochs"] == 3
    assert recovery["checkpoint_timesteps"] == 72
    assert recovery["committed_timesteps"] == 36
    assert recovery["discarded_unupdated_steps"] == 36
    assert recovery["sampler_reinitialized"] is True
    history = json.loads((args.out / "eval/workloads.json").read_text())
    assert [r["timesteps"] for r in history] == [36, 72, 108]
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == before
