"""三模型共用两套 MLP 主体，按样本的模型 ID 选择专属动作头和价值头。"""
from functools import partial

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .execution import MODEL_VARIANTS


class StateFeatures(BaseFeaturesExtractor):
    """最后一维只随 rollout 保存以便路由，不进入 Actor/Critic 的线性层。"""

    def __init__(self, observation_space):
        super().__init__(observation_space, observation_space.shape[0] - 1)

    def forward(self, observations):
        return observations[..., :-1]


class ModelHeadPolicy(ActorCriticPolicy):
    def __init__(self, *args, head_count=len(MODEL_VARIANTS), **kwargs):
        self.head_count = head_count
        kwargs["features_extractor_class"] = StateFeatures
        super().__init__(*args, **kwargs)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), head_count=self.head_count)

    def _build(self, lr_schedule):
        self._build_mlp_extractor()
        self.action_heads = nn.ModuleList([
            self.action_dist.proba_distribution_net(latent_dim=self.mlp_extractor.latent_dim_pi)
            for _ in range(self.head_count)
        ])
        self.value_heads = nn.ModuleList([
            nn.Linear(self.mlp_extractor.latent_dim_vf, 1) for _ in range(self.head_count)
        ])
        if self.ortho_init:
            self.mlp_extractor.apply(partial(self.init_weights, gain=np.sqrt(2)))
            self.action_heads.apply(partial(self.init_weights, gain=0.01))
            self.value_heads.apply(partial(self.init_weights, gain=1))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    @staticmethod
    def _select(heads, latent, model_ids):
        # 一个 mini-batch 可混合三个模型；每一行独立选头，不能按整个 batch 选头。
        outputs = torch.stack([head(latent) for head in heads], dim=1)
        rows = torch.arange(latent.shape[0], device=latent.device)
        return outputs[rows, model_ids]

    def _distribution(self, latent_pi, model_ids):
        logits = self._select(self.action_heads, latent_pi, model_ids)
        return self.action_dist.proba_distribution(action_logits=logits)

    def forward(self, obs, deterministic=False):
        model_ids = obs[..., -1].long()
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(obs))
        values = self._select(self.value_heads, latent_vf, model_ids)
        distribution = self._distribution(latent_pi, model_ids)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), values, log_prob

    def evaluate_actions(self, obs, actions):
        model_ids = obs[..., -1].long()
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(obs))
        distribution = self._distribution(latent_pi, model_ids)
        values = self._select(self.value_heads, latent_vf, model_ids)
        return values, distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        latent_pi = self.mlp_extractor.forward_actor(self.extract_features(obs))
        return self._distribution(latent_pi, obs[..., -1].long())

    def predict_values(self, obs):
        latent_vf = self.mlp_extractor.forward_critic(self.extract_features(obs))
        return self._select(self.value_heads, latent_vf, obs[..., -1].long())
