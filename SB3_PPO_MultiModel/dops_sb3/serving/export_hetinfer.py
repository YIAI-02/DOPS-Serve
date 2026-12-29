"""把连续批次 PPO 的指定模型头导出成 Het-Infer 可直接加载的 SB3 策略。"""
import argparse
import json
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from ..execution import QWEN3, SCALE_MODELS


def export_head(model, name, path):
    policy = model.policy
    head = (SCALE_MODELS if name in SCALE_MODELS else QWEN3).index(name)
    # SB3 用这两个空间构造标准策略。训练时的最后一维模型编号只用于选头。
    env = gym.Env()
    space = model.observation_space
    env.observation_space = gym.spaces.Box(space.low[:-1], space.high[:-1], dtype=space.dtype)
    env.action_space = model.action_space
    target = PPO("MlpPolicy", env, device="cpu", policy_kwargs=dict(
        net_arch=policy.net_arch, activation_fn=policy.activation_fn, ortho_init=False))
    target.policy.mlp_extractor.load_state_dict(policy.mlp_extractor.state_dict())
    target.policy.action_net.load_state_dict(policy.action_heads[head].state_dict())
    target.policy.value_net.load_state_dict(policy.value_heads[head].state_dict())
    target.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", default="last_model.zip", help="Path relative to the run directory")
    args = parser.parse_args()
    exp = json.loads((args.run / "experiment.json").read_text())
    if ("serving" not in exp or exp["timeline_baseline"] not in (None, "pd")
            or exp["model_id_order"] not in (list(QWEN3), list(SCALE_MODELS))):
        raise ValueError("Expected the current matched or scale model order and supported time reference")
    workloads = json.loads((args.run / "workloads.json").read_text())
    model = PPO.load(args.run / args.checkpoint, device="cpu")
    out = args.run / "hetinfer" / Path(args.checkpoint).stem
    out.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(w["model_variant"] for w in workloads["train"]):
        path = out / f"{name}.zip"
        export_head(model, name, path)
        print(path)


if __name__ == "__main__":
    main()
