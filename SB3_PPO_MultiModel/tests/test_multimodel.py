"""模型切换、完整奖励、采样恢复和跨模型策略重载的行为验证。"""
from collections import Counter
import json

import numpy as np
import pytest
from stable_baselines3 import PPO

from dops_sb3.env import PlacementEnv
from dops_sb3.execution import (MODEL_VARIANTS, ROOT, ensure_new_output, full_replay,
                                model_shapes, segment_count, workload_key)
from dops_sb3.train import evaluate_workloads


WORKLOADS = [{"model_variant": model, "prefill_len": 64, "batch": 1, "decode_len": 4}
             for model in ("1.8b", "7b", "14b")]


@pytest.fixture(scope="module")
def model_context():
    env = PlacementEnv(variant="C", workloads=WORKLOADS, max_refresh_interval=256)
    return env.evaluators, env.normalizations


def test_formal_experiment_and_candidates():
    spec = json.loads((ROOT / "configs/multimodel432.json").read_text())
    assert len(spec["train"]) == len({workload_key(w) for w in spec["train"]}) == 432
    assert Counter(w["model_variant"] for w in spec["train"]) == {"1.8b": 144, "7b": 144, "14b": 144}
    assert {w["batch"] for w in spec["train"]} == {1, 4, 8, 16}
    assert {w["prefill_len"] for w in spec["train"]} == {64, 256, 512, 1024, 2048, 4096}
    assert {w["decode_len"] for w in spec["train"]} == {64, 256, 512, 1024, 2048, 4096}
    assert all(w["prefill_len"] + w["decode_len"] <= 8192 for w in spec["train"])
    assert all(segment_count(w["decode_len"], 256) == 17 for w in spec["train"])
    assert spec["training_timesteps"] == dict.fromkeys("ABCD", 1002240)
    assert spec["heldout"] == []
    candidates = json.loads((ROOT / "configs/bifocal_multimodel64.json").read_text())
    assert len(candidates) == 64
    added = [p for name, p in candidates.items() if name.startswith("expanded_")]
    assert len(added) == 48 and len({tuple(sorted(p.items())) for p in added}) == 48
    assert all(p["far_mode"] == "both" and p["eta"] == p["amort_alpha"] == 0 for p in added)
    assert all(p["gamma"] != 0 or p["h"] == 2 for p in added)
    assert any(p["h"] == 4 for p in added) and any(p["reuse_window"] == 2048 for p in added)


@pytest.mark.parametrize("variant,dimension", [("A", 21), ("B", 29), ("C", 12), ("D", 21)])
def test_model_switch_full_reward_and_state(model_context, variant, dimension):
    evaluators, normalizations = model_context
    env = PlacementEnv(variant=variant, workloads=WORKLOADS, evaluators=evaluators,
                       normalizations=normalizations, max_refresh_interval=256)
    for index in (1, 2, 0, 1):
        workload = WORKLOADS[index]
        model = workload["model_variant"]
        obs, _ = env.reset(options={"workload": workload})
        assert obs.shape == (dimension,)
        np.testing.assert_array_equal(obs[-3:], np.eye(3)[MODEL_VARIANTS.index(model)])
        assert env.evaluator.shape.layer_num == (40 if model == "14b" else 28)
        assert env.snapshot.now == 0 and set(env.snapshot.kv_written_tokens.values()) == {0}
        plans = np.random.default_rng(23).integers(0, 2, (env.episode_steps // (1 if env.segment_actions else 9), 9))
        reference = full_replay(evaluators[model], plans.tolist(), 64, 1, 4, 256)
        rewards = []
        for action in plans if env.segment_actions else plans.reshape(-1):
            obs, reward, done, _, info = env.step(action)
            assert env.observation_space.contains(obs)
            rewards.append(reward)
        assert done and info["model_variant"] == model
        assert info["latency_s"] == reference.now
        assert sum(rewards) == pytest.approx(-reference.now / normalizations[workload_key(workload)])
        assert env.snapshot.scheduler.buffer == reference.scheduler.buffer


def test_all_npu_normalizes_each_model_independently(model_context):
    evaluators, normalizations = model_context
    assert len(set(normalizations.values())) == 3
    env = PlacementEnv(variant="C", workloads=WORKLOADS, evaluators=evaluators,
                       normalizations=normalizations, max_refresh_interval=256)
    class AllNpu:
        def predict(self, obs, deterministic):
            return np.zeros(9, dtype=int), None
    result = evaluate_workloads(AllNpu(), env, WORKLOADS)
    assert result["normalized_latency"] == pytest.approx(1)
    assert all(x["normalized_latency"] == pytest.approx(1) for x in result["by_model"].values())


@pytest.mark.parametrize("variant", list("ABCD"))
def test_pd_scales_timeline_and_reward_but_preserves_npu_speedup(model_context, variant):
    evaluators, normalizations = model_context
    pd_times = {workload_key(w): full_replay(evaluators[w["model_variant"]],
                [[0] * 9] + [[1] * 9] * 4, 64, 1, 4, 256).now for w in WORKLOADS}
    kwargs = dict(variant=variant, workloads=WORKLOADS, evaluators=evaluators,
                  normalizations=normalizations, max_refresh_interval=256)
    old, pd = PlacementEnv(**kwargs), PlacementEnv(**kwargs, reward_normalizations=pd_times)
    for workload in WORKLOADS:
        before, _ = old.reset(options={"workload": workload})
        after, _ = pd.reset(options={"workload": workload})
        np.testing.assert_array_equal(before, after)
        plans = np.asarray([[0] * 9] + [[1] * 9] * 4)
        rewards, operator_rewards = [], []
        for action in plans if pd.segment_actions else plans.reshape(-1):
            before, *_ = old.step(action)
            after, reward, done, _, info = pd.step(action)
            if variant in "AC":
                np.testing.assert_allclose(after[:3], before[:3] * normalizations[workload_key(workload)]
                                           / pd_times[workload_key(workload)], rtol=1e-6)
                np.testing.assert_array_equal(before[3:], after[3:])
            else:
                np.testing.assert_array_equal(before, after)
            rewards.append(reward)
            operator_rewards.extend(info.get("operator_rewards", []))
        assert done and sum(rewards) == pytest.approx(-1)
        if variant in "AB":
            assert sum(operator_rewards) == pytest.approx(-1)
        assert info["latency_s"] == pd_times[workload_key(workload)]
        assert info["speedup"] == pytest.approx(normalizations[workload_key(workload)] / info["latency_s"])


@pytest.mark.parametrize("variant", list("ABCD"))
def test_one_hot_is_fixed_for_reordered_and_single_model_workloads(model_context, variant):
    evaluators, normalizations = model_context
    for workloads in (WORKLOADS[::-1], [WORKLOADS[2]], [WORKLOADS[1]]):
        env = PlacementEnv(variant=variant, workloads=workloads, evaluators=evaluators,
                           normalizations=normalizations, max_refresh_interval=256)
        for workload in workloads:
            obs, _ = env.reset(options={"workload": workload})
            expected = {"1.8b": [1, 0, 0], "7b": [0, 1, 0], "14b": [0, 0, 1]}[workload["model_variant"]]
            np.testing.assert_array_equal(obs[-3:], expected)
            np.testing.assert_array_equal(env.observation_space.high[-3:], np.ones(3))


def test_pending_episode_resume_restores_model_and_prefix(model_context):
    evaluators, normalizations = model_context
    kwargs = dict(variant="B", workloads=WORKLOADS, evaluators=evaluators,
                  normalizations=normalizations, max_refresh_interval=256, checkpoint_episodes=True)
    env = PlacementEnv(**kwargs)
    env.reset(seed=71, options={"workload": WORKLOADS[2]})
    for action in (1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1):
        obs, *_ = env.step(action)
    restored = PlacementEnv(**kwargs, resume_episode=env.sampling_state())
    resumed, _ = restored.reset()
    np.testing.assert_array_equal(resumed, obs)
    assert restored.workload == env.workload
    assert restored.snapshot.scheduler.buffer == env.snapshot.scheduler.buffer
    assert restored.reset()[1] == env.reset()[1]


@pytest.mark.parametrize("variant", list("ABCD"))
def test_native_policy_reload_keeps_three_model_actions(model_context, tmp_path, variant):
    evaluators, normalizations = model_context
    env = PlacementEnv(variant=variant, workloads=WORKLOADS, evaluators=evaluators,
                       normalizations=normalizations, max_refresh_interval=256)
    model = PPO("MlpPolicy", env, n_steps=18, batch_size=6, n_epochs=1, seed=2,
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}}, device="cpu")
    model.save(tmp_path / "policy")
    restored = PPO.load(tmp_path / "policy.zip", env=env, device="cpu")
    for workload in WORKLOADS:
        obs, _ = env.reset(options={"workload": workload})
        np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0], restored.predict(obs, deterministic=True)[0])


def test_old_results_are_not_valid_new_outputs(tmp_path, monkeypatch):
    from dops_sb3 import execution
    monkeypatch.setattr(execution, "ROOT", tmp_path / "SB3_PPO_MultiModel")
    with pytest.raises(ValueError, match="单模型目录已保留"):
        ensure_new_output(tmp_path / "SB3_PPO/runs/new_multimodel")
    assert ensure_new_output(tmp_path / "new") == tmp_path / "new"


def test_onehot_hpc_outputs_preserve_original_single_model_directory(tmp_path, monkeypatch):
    from dops_sb3 import execution
    root = tmp_path / "DOPSRT_SB3_PPO_OneHot"
    monkeypatch.setattr(execution, "ROOT", root)
    assert ensure_new_output(root / "runs/new") == root / "runs/new"
    with pytest.raises(ValueError, match="单模型目录已保留"):
        ensure_new_output(tmp_path / "DOPSRT_SB3_PPO/runs/new")


def test_context_limit_is_enforced_for_multimodel_cases():
    workload = {"model_variant": "14b", "prefill_len": 8192, "batch": 1, "decode_len": 64}
    with pytest.raises(ValueError, match="上下文上限"):
        PlacementEnv(variant="C", workloads=[workload], normalizations={workload_key(workload): 1})


@pytest.mark.parametrize('decode,stride', [(64, 4), (256, 16), (1024, 64), (4096, 256)])
def test_bifocal_search_and_replay_pass_workload_stride(monkeypatch, tmp_path, decode, stride):
    from dops_sb3 import bifocal_multimodel as bifocal
    workload = {'model_variant': '1.8b', 'prefill_len': 64, 'batch': 1, 'decode_len': decode}
    calls = []
    def trial(params, seed, **kwargs):
        calls.append(kwargs)
        return {'total_ms': 1}
    monkeypatch.setattr(bifocal, 'run_trial', trial)
    monkeypatch.setattr(bifocal, 'verify_replay', lambda result: 1)
    bifocal._trial((0, 'fixed', {}, workload, 256))
    bifocal._replay(({}, workload, 256, 1, tmp_path / 'plan.json.gz'))
    assert len(calls) == 2
    assert all(call['refresh_interval'] == stride and call['max_refresh_interval'] == 256 for call in calls)
