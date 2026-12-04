"""验证模型 ID 路由、PD 观测、梯度归属和策略独立重载。"""
import numpy as np
import pytest
import torch
from gymnasium import spaces

from dops_sb3.env import PlacementEnv
from dops_sb3.execution import MODEL_VARIANTS, workload_key
from dops_sb3.model_head_policy import ModelHeadPolicy


@pytest.mark.parametrize("state_dim,action_space,parameters", [
    (18, spaces.Discrete(2), 11337),
    (26, spaces.Discrete(2), 12361),
    (9, spaces.MultiBinary(9), 11550),
    (18, spaces.MultiBinary(9), 12702),
])
def test_mixed_model_routes_all_policy_entry_points(tmp_path, state_dim, action_space, parameters):
    policy = ModelHeadPolicy(spaces.Box(-np.inf, np.inf, (state_dim + 1,), dtype=np.float32),
                             action_space, lambda _: 3e-4,
                             net_arch={"pi": [64, 64], "vf": [64, 64]})
    assert sum(p.numel() for p in policy.parameters()) == parameters
    states = torch.randn(1, state_dim).repeat(4, 1)
    ids = torch.tensor([2, 0, 1, 2])
    obs = torch.cat((states, ids[:, None]), dim=1)
    features = policy.extract_features(obs)
    torch.testing.assert_close(features, states)
    latent_pi, latent_vf = policy.mlp_extractor(features)
    torch.testing.assert_close(latent_pi, latent_pi[:1].expand_as(latent_pi))
    torch.testing.assert_close(latent_vf, latent_vf[:1].expand_as(latent_vf))
    with torch.no_grad():
        for index, (actor, critic) in enumerate(zip(policy.action_heads, policy.value_heads)):
            actor.weight.zero_()
            actor.bias.copy_(torch.linspace(-1, 1, actor.out_features) * (index + 1))
            critic.weight.zero_()
            critic.bias.fill_(10 * (index + 1))
    actions, values, log_prob = policy(obs, deterministic=True)
    torch.testing.assert_close(values[:, 0], (ids + 1).float() * 10)
    torch.testing.assert_close(policy.predict_values(obs), values)
    evaluated_values, evaluated_log_prob, entropy = policy.evaluate_actions(obs, actions)
    torch.testing.assert_close(evaluated_values, values)
    torch.testing.assert_close(evaluated_log_prob, log_prob)
    distribution = policy.get_distribution(obs)
    torch.testing.assert_close(distribution.log_prob(actions), log_prob)
    torch.testing.assert_close(distribution.entropy(), entropy)
    logits = torch.stack([policy.action_heads[int(i)].bias for i in ids])
    expected = (logits.softmax(-1) if isinstance(action_space, spaces.Discrete) else logits.sigmoid())
    torch.testing.assert_close(distribution.distribution.probs, expected)
    policy.save(tmp_path / "policy.pt")
    restored = ModelHeadPolicy.load(tmp_path / "policy.pt", device="cpu")
    restored_actions, restored_values, restored_log_prob = restored(obs, deterministic=True)
    torch.testing.assert_close(restored_actions, actions)
    torch.testing.assert_close(restored_values, values)
    torch.testing.assert_close(restored_log_prob, log_prob)


@pytest.mark.parametrize("action_space", [spaces.Discrete(2), spaces.MultiBinary(9)])
def test_sample_gradients_only_reach_selected_heads(action_space):
    torch.manual_seed(7)
    policy = ModelHeadPolicy(spaces.Box(-np.inf, np.inf, (19,), dtype=np.float32),
                             action_space, lambda _: 3e-4)
    obs = torch.cat((torch.randn(4, 18), torch.ones(4, 1)), dim=1)
    actions, values, log_prob = policy(obs)
    policy.optimizer.zero_grad()
    (values.square().mean() - log_prob.mean()).backward()
    for heads in (policy.action_heads, policy.value_heads):
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in heads[1].parameters())
        for index in (0, 2):
            assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in heads[index].parameters())
    for trunk in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in trunk.parameters())


@pytest.fixture(scope="module")
def context():
    workloads = [{"model_variant": model, "prefill_len": 64, "batch": 1, "decode_len": 4}
                 for model in MODEL_VARIANTS]
    normalizations = {workload_key(w): 10.0 for w in workloads}
    rewards = {workload_key(w): 4.0 for w in workloads}
    env = PlacementEnv(variant="C", workloads=workloads, normalizations=normalizations)
    return workloads, env.evaluators, normalizations, rewards


@pytest.mark.parametrize("variant,dimension", [("A", 19), ("B", 27), ("C", 10), ("D", 19)])
def test_model_ids_and_pd_timeline_do_not_change_speedup(context, variant, dimension):
    workloads, evaluators, normalizations, rewards = context
    env = PlacementEnv(variant=variant, workloads=workloads, evaluators=evaluators,
                       normalizations=normalizations, reward_normalizations=rewards,
                       model_heads=True)
    for model_id in (2, 0, 1):
        obs, _ = env.reset(options={"workload": workloads[model_id]})
        assert obs.shape == (dimension,) and obs[-1] == model_id
        assert env.observation_space.contains(obs)
        if variant in "AC":
            for device, seconds in zip(env.evaluator.compiler.devices, (2.0, 3.0, 6.0)):
                env.snapshot.scheduler.avail[device] = seconds
            np.testing.assert_array_equal(env._observation()[:3], [0.5, 0.75, 1.5])
        env.snapshot.now = 6.0
        env.steps = env.episode_steps
        _, reward, done, _, info = env._finish_step(6.0)
        assert done and reward == -1.5
        assert info["speedup"] == pytest.approx(10 / 6)
    # 单模型评估也使用固定的全局编号，14B 不能因为排在子集首位而选到 1.8B 头。
    subset = PlacementEnv(variant=variant, workloads=workloads[2:], evaluators=evaluators,
                          normalizations=normalizations, reward_normalizations=rewards,
                          model_heads=True)
    assert subset.reset()[0][-1] == 2
