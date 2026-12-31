"""直接调用 SB3 PPO、Monitor、EvalCallback 与原生日志。"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import platform
import shutil
import time
import tempfile
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback, EventCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor, ResultsWriter
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from .env import SEGMENT_VARIANTS, PlacementEnv
from .execution import (DECODE_LENGTH, EPISODE_STEPS, MODEL_VARIANTS, OPERATORS, ROOT, SEGMENTS,
                        HARDWARE, QWEN3, SCALE_MODELS, environment_path, ensure_new_output, full_replay, make_evaluator, model_shapes, segment_count, workload_key)
from .model_head_policy import ModelHeadPolicy
from .serving.batch_queue import require_native
from .serving.env import (MIXED_METRICS, MIXED_RULE, STATE_FIELDS, ServingEnv, check_pipeline_baselines, decode_interval,
                          prepare_workloads, sampling_groups, serving_baselines)


def placement_env(*args, serving=None, mixed_refresh=False, **kwargs):
    if serving is not None:
        return ServingEnv(*args, serving=serving, mixed_refresh=mixed_refresh, **kwargs)
    return PlacementEnv(*args, **kwargs)


def write_json(path, data, *, compact=False):
    path.write_text(json.dumps(data, indent=None if compact else 2, ensure_ascii=False,
                               separators=(",", ":") if compact else None) + "\n", encoding="utf-8")


def service_metrics(env):
    base = env.unwrapped
    if isinstance(base, ServingEnv):
        return base.metrics()
    times, length = base.token_times, base.decode_length
    return {"prefill_completion_s": times[0], "ttft_s": times[1], "e2e_s": times[-1],
            "tpot_s": (times[-1] - times[1]) / (length - 1) if length > 1 else None,
            "output_tokens_per_s": base.workload["batch"] * length / times[-1]}


def evaluate_policy(model, env, workload=None):
    obs, _ = env.reset(options={"workload": workload} if workload is not None else None)
    rewards, actions = [], []
    operator_rewards = []
    log_batches = isinstance(env.unwrapped, ServingEnv) and (env.unwrapped.mixed_refresh or
        env.unwrapped.variant.endswith("_plus2") or "requests" in env.unwrapped.workload)
    scheduled, retries = [], []
    terminated = False
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, _, info = env.step(action)
        actions.extend(np.asarray(action).reshape(-1).astype(int).tolist())
        rewards.append(reward)
        if log_batches:
            if info["batch_retries"]:
                retries.extend([len(scheduled), list(old), list(new)] for old, new in info["batch_retries"])
            scheduled.append([info["scheduled_prefill_tokens"], info["scheduled_decode_requests"]])
        if env.unwrapped.max_refresh_interval is not None and "operator_rewards" in info:
            operator_rewards.append(info["operator_rewards"])
    result = {"reward": float(sum(rewards)), "latency_s": info["latency_s"],
              "speedup": info["speedup"], "actions": actions}
    if isinstance(env.unwrapped, ServingEnv):
        result.update(prefill_decisions=info["prefill_decisions"], decode_decisions=info["decode_decisions"])
        if log_batches:
            result.update({k:info[k] for k in MIXED_METRICS})
            result.update(scheduled_batches=scheduled, batch_retries=retries)
    if operator_rewards:
        result["operator_rewards"] = operator_rewards
    if env.unwrapped.record_token_times:
        result.update(service_metrics(env))
    return result


def _init_evaluation(policy_path, variant, workloads, normalizations, refresh_cap, reward_normalizations,
                     record_token_times, model_heads, policy_class, environment, serving, mixed_refresh):
    global _eval_policy, _eval_env
    torch.set_num_threads(1)
    _eval_policy = policy_class.load(policy_path, device="cpu")
    _eval_env = placement_env(serving=serving, mixed_refresh=mixed_refresh, variant=variant, workloads=workloads, normalizations=normalizations,
                             max_refresh_interval=refresh_cap, reward_normalizations=reward_normalizations,
                             record_token_times=record_token_times, model_heads=model_heads, environment=environment)


def _evaluate_one(workload):
    return workload_key(workload), {**workload, **evaluate_policy(_eval_policy, _eval_env, workload)}


def evaluate_workloads(model, env, workloads, workers=1):
    if workers > 1 and len(workloads) > 1:
        base = env.unwrapped
        with tempfile.TemporaryDirectory() as directory:
            policy_path = Path(directory) / "policy.pt"
            model.policy.save(policy_path)
            with mp.get_context("forkserver").Pool(
                min(workers, len(workloads)), initializer=_init_evaluation,
                initargs=(policy_path, base.variant, workloads, base.normalizations, base.max_refresh_interval,
                          base.reward_normalizations, base.record_token_times, base.model_heads, type(model.policy), base.environment,
                          getattr(base, "serving", None), getattr(base, "mixed_refresh", False)),
            ) as pool:
                ordered = sorted(workloads, key=lambda w: w.get("decode_len", DECODE_LENGTH), reverse=True)
                completed = dict(pool.imap_unordered(_evaluate_one, ordered))
        results = {workload_key(w): completed[workload_key(w)] for w in workloads}
    else:
        results = {workload_key(w): {**w, **evaluate_policy(model, env, w)} for w in workloads}
    reward = float(np.mean([r["reward"] for r in results.values()]))
    evaluation = {"reward": reward, "normalized_latency": -reward, "workloads": results}
    if "model_variant" in workloads[0]:
        evaluation["by_model"] = {
            name: {"normalized_latency": float(np.mean([-r["reward"] for r in results.values() if r["model_variant"] == name])),
                   "mean_latency_s": float(np.mean([r["latency_s"] for r in results.values() if r["model_variant"] == name]))}
            for name in dict.fromkeys(w["model_variant"] for w in workloads)}
    return evaluation


def baselines(evaluator, normalization_s, random_episodes, seed, prompt_length=64, batch=1,
              decode_length=DECODE_LENGTH, max_refresh_interval=None):
    segments = segment_count(decode_length, max_refresh_interval)
    fixed = {
        "all_npu": [[0] * 9] * segments,
        "all_pim": [[1] * 9] * segments,
        "prefill_npu_decode_pim": [[0] * 9] + [[1] * 9] * (segments - 1),
    }
    result = {}
    workload = {"prefill_len": prompt_length, "batch": batch, "decode_len": decode_length}
    key = workload_key(workload)
    env = PlacementEnv(evaluator, variant="C", workloads=[workload], normalizations={key: 1.0},
                       max_refresh_interval=max_refresh_interval, record_token_times=True)
    for name, plans in fixed.items():
        env.reset(options={"workload": workload})
        for plan in plans:
            env.step(np.asarray(plan))
        latency = env.snapshot.now
        if name == "all_npu" and normalization_s is None:
            normalization_s = latency
        result[name] = {"latency_s": latency, "reward": -latency / normalization_s,
                        "speedup": normalization_s / latency, **service_metrics(env)}
    env.close()
    if random_episodes:
        rng = np.random.default_rng(seed)
        latencies = [full_replay(evaluator, rng.integers(0, 2, (segments, 9)).tolist(),
                                prompt_length, batch, decode_length, max_refresh_interval).now for _ in range(random_episodes)]
        result["random"] = {"episodes": random_episodes, "latencies_s": latencies,
                            "reward_mean": -float(np.mean(latencies)) / normalization_s,
                            "latency_mean_s": float(np.mean(latencies)),
                            "latency_std_s": float(np.std(latencies))}
    return result


class AtEnvironmentSteps(EventCallback):
    """在首次跨过每个累计环境步阈值时触发，向量步可能跨过目标值。"""

    def __init__(self, period, callbacks):
        super().__init__(CallbackList(callbacks))
        self.period = period
        self.complete_episodes = 0

    def _on_step(self):
        self.complete_episodes += sum("episode" in info for info in self.locals["infos"])
        previous = self.num_timesteps - self.training_env.num_envs
        if previous // self.period < self.num_timesteps // self.period:
            return self._on_event()
        return True


class WorkloadEvalCallback(BaseCallback):
    """明确遍历固定工况集；评估不使用训练环境的随机数。"""

    def __init__(self, env, workloads, out, workers=1, resume=False):
        super().__init__()
        self.env, self.workloads, self.out = env, workloads, out
        self.workers = workers
        history_path = out / "eval/workloads.json"
        self.history = json.loads(history_path.read_text()) if resume and history_path.exists() else []
        self.best_reward = max((r["reward"] for r in self.history), default=-np.inf)
        (out / "eval").mkdir(exist_ok=resume)
        (out / "best").mkdir(exist_ok=resume)

    def _on_step(self):
        result = evaluate_workloads(self.model, self.env, self.workloads, self.workers)
        self.history.append({"timesteps": self.num_timesteps, "training_epochs": self.model._n_updates,
                             "complete_episodes": self.parent.complete_episodes, **result})
        write_json(self.out / "eval/workloads.json", self.history, compact=True)
        np.savez(self.out / "eval/evaluations.npz",
                 timesteps=[r["timesteps"] for r in self.history],
                 results=[[v["reward"] for v in r["workloads"].values()] for r in self.history],
                 latencies_s=[[v["latency_s"] for v in r["workloads"].values()] for r in self.history],
                 workload_ids=[workload_key(w) for w in self.workloads])
        self.logger.record("eval/mean_reward", result["reward"])
        self.logger.record("eval/normalized_latency", result["normalized_latency"])
        for key, values in result["workloads"].items():
            # 终端会截断长轨迹名，导致不同速度的键冲突。CSV 和 TensorBoard 保留完整名称。
            self.logger.record(f"eval/{key}/latency_s", values["latency_s"],
                               exclude="stdout" if "trace_id" in values else None)
        if result["reward"] > self.best_reward:
            self.best_reward = result["reward"]
            self.model.save(self.out / "best/best_model")
        self.logger.dump(self.num_timesteps)
        return True


class LatencyCallback(BaseCallback):
    def __init__(self, reward_assignment="operator"):
        super().__init__()
        self.reward_assignment = reward_assignment

    def _on_step(self):
        for lane, info in enumerate(self.locals["infos"]):
            if self.reward_assignment == "operator" and "operator_rewards" in info:
                # SB3 此时尚未 add 当前步。前八行已入库，第九项经 rewards 写入当前行。
                buffer = self.locals["rollout_buffer"]
                end = buffer.pos
                if (end + 1) % len(OPERATORS):
                    raise RuntimeError("An operator segment crossed the PPO rollout boundary")
                rewards = info["operator_rewards"]
                buffer.rewards[end - len(OPERATORS) + 1:end, lane] = rewards[:-1]
                self.locals["rewards"][lane] = rewards[-1]
            if "episode" in info:
                self.logger.record_mean("rollout/latency_s", info["latency_s"])
                self.logger.record_mean("rollout/speedup", info["speedup"])
        return True


def train(args):
    out = ensure_new_output(args.out)
    reward_baseline = getattr(args, "reward_baseline", "all_npu")
    model_heads = getattr(args, "model_heads", False)
    if model_heads and reward_baseline != "pd":
        raise ValueError("Model-head training requires PD reward")
    reward_assignment = (getattr(args, "reward_assignment", "operator")
                         if args.variant in ("A", "B") else "segment")
    sampling = getattr(args, "sampling", "random")
    mixed_refresh = getattr(args, "mixed_refresh", False)
    timed_job = getattr(args, "slurm_resume", False)
    pointer = out / "resume_next"
    resume_dir = out / pointer.read_text() if timed_job and pointer.exists() else None
    checkpoint = getattr(args, "recover_checkpoint", None)
    source = getattr(args, "continue_from", None)
    if checkpoint is not None:
        checkpoint = checkpoint.resolve()
        source = checkpoint.parent.parent
    continuing = source is not None and resume_dir is None
    # 续训和时限重排必须沿用原奖励；更换目标需新建从头训练。
    previous_path = source if continuing else out if resume_dir is not None else None
    if previous_path is not None:
        previous_experiment = json.loads((previous_path / "experiment.json").read_text())
        if previous_experiment["variant"] != args.variant:
            raise ValueError("Cannot change state variant while continuing or resuming")
        if previous_experiment.get("model_heads", False) != model_heads:
            raise ValueError("Cannot change model-head architecture while continuing or resuming")
        if previous_experiment.get("reward_baseline", "all_npu") != reward_baseline:
            raise ValueError("Cannot change reward baseline while continuing or resuming; start a new run")
        previous_assignment = previous_experiment.get("reward_assignment", "operator" if args.variant in ("A", "B") else "segment")
        if previous_assignment != reward_assignment:
            raise ValueError("Cannot change reward assignment while continuing or resuming; start a new run")
    workload_config = json.loads(args.workloads.read_text()) if args.workloads is not None else None
    if args.workloads is None and args.variant in STATE_FIELDS:
        scale = getattr(args, "hardware", None) == "system2_scale"
        grid = "fast_scale_288.json" if scale else "fast_qwen3_288.json"
        workload_config = json.loads((ROOT / "configs" / grid).read_text())
        if args.smoke:
            workload_config["train"] = [
                dict(model_variant=name, batch=4, prefill_len=128, decode_len=16) for name in (SCALE_MODELS if scale else QWEN3)
            ]
    serving = workload_config.get("serving") if workload_config else None
    if workload_config and workload_config["train"][0].get("model_variant") in SCALE_MODELS:
        require_native(serving)
        if args.variant not in STATE_FIELDS or reward_baseline != "pd":
            raise ValueError("RLPlace scale training requires a registered state with same-batch PD")
    if sampling != "random" and (serving is None or args.n_envs < 2):
        raise ValueError("Grouped sampling requires parallel serving environments")
    if serving is not None:
        prepare_workloads(workload_config)
        if sampling != "random" and not args.smoke:
            groups = sampling_groups(workload_config["train"], args.n_envs, sampling)
            if any(sum(map(len, g.values())) < args.n_envs for g in groups):
                raise ValueError("A sampling group is smaller than n_envs. Use --sampling cost or fewer environments.")
        if previous_path is not None and (previous_experiment.get("sampling") != sampling
                or previous_experiment.get("decode_interval") != ServingEnv.interval_rule):
            raise ValueError("Cannot change sampling or Decode interval when resuming")
        if args.variant not in STATE_FIELDS or not model_heads:
            raise ValueError("Use a serving state with --model-heads --reward-baseline pd")
        if previous_path is not None and (
                previous_experiment.get("mixed_refresh", False) != mixed_refresh or
                (mixed_refresh and previous_experiment.get("mixed_rule") != MIXED_RULE)):
            raise ValueError("Cannot change mixed refresh when resuming")
    elif mixed_refresh:
        raise ValueError("--mixed-refresh requires serving workloads")
    if previous_path is not None and serving is not None and previous_experiment.get("decision_unit") != ServingEnv.decision_unit:
        raise ValueError("Cannot resume per-forward training with segment decisions")
    if serving is None and args.variant in STATE_FIELDS:
        raise ValueError("Serving state variants require serving workloads")
    if previous_path is not None and serving is not None and previous_experiment.get("state_fields") != list(STATE_FIELDS[args.variant]):
        raise ValueError("Cannot resume a model using a different observation layout")
    if previous_path is not None and previous_experiment.get("serving") != serving:
        raise ValueError("Cannot change serving, warmup or scheduler settings when resuming")
    if previous_path is not None and serving is not None:
        check_pipeline_baselines(json.loads((previous_path / "baselines.json").read_text()), serving)
    variant_name = workload_config["train"][0].get("model_variant") if workload_config else None
    environment = environment_path(getattr(args, "hardware", None), variant_name)
    if serving is not None:
        for w in workload_config["train"] + workload_config["heldout"]:
            environment_path(getattr(args, "hardware", None), w["model_variant"])
    environment_config = json.loads((ROOT / environment).read_text())
    if previous_path is not None:
        if json.loads((previous_path / "environment_config.json").read_text()) != environment_config:
            raise ValueError("Cannot change hardware or timing while continuing or resuming")
    source_summary = None
    if continuing:
        source = source.resolve()
        if checkpoint is not None:
            from .checkpoint_recovery import prepare_checkpoint_recovery
            source_summary = prepare_checkpoint_recovery(checkpoint, out)
        else:
            source_summary = json.loads((source / "summary.json").read_text())
            shutil.copytree(source, out)
            (out / "summary.json").unlink()
            (out / "last_model.zip").unlink()
    else:
        out.mkdir(parents=True, exist_ok=resume_dir is not None)
    state = None
    if resume_dir is not None:
        with (resume_dir / "sampling.pkl").open("rb") as handle:
            state = pickle.load(handle)
    torch.set_num_threads(1)
    config = json.loads((ROOT / "configs/ppo.json").read_text())
    if model_heads:
        model_order = SCALE_MODELS if variant_name in SCALE_MODELS else (QWEN3 if variant_name in QWEN3 else MODEL_VARIANTS)
        config["policy_kwargs"]["head_count"] = len(model_order)
    width = getattr(args, "hidden_size", None)
    if width is not None:
        config["policy_kwargs"]["net_arch"] = {"pi": [width, width], "vf": [width, width]}
    n_envs = args.n_envs
    episode_steps = SEGMENTS if args.variant in SEGMENT_VARIANTS else EPISODE_STEPS
    refresh_cap = workload_config.get("max_refresh_interval") if workload_config else None
    eval_workers = n_envs if serving is not None or refresh_cap is not None else 1
    known_decode = workload_config is not None and "decode_len" in workload_config["train"][0]
    if workload_config is not None:
        if state is not None and json.loads((out / "workloads.json").read_text()) != workload_config:
            raise ValueError("Cannot resume this run with a different workload configuration")
        write_json(out / "workloads.json", workload_config)
    if known_decode:
        budget_variant = "C" if args.variant in STATE_FIELDS else args.variant
        total_steps = workload_config["training_timesteps"][budget_variant]
        period = total_steps // workload_config["periodic_evaluations"]
    else:
        if workload_config:
            assert workload_config["decode_len"] == DECODE_LENGTH
        total_steps = (workload_config["training_episodes"] if workload_config else 10_000) * episode_steps
        period = (workload_config["evaluation_episodes"] if workload_config else 100) * episode_steps
    config.update(seed=args.seed, total_timesteps=total_steps, eval_freq=period, checkpoint_freq=period)
    if args.smoke:
        smoke_rollout = (252 if args.variant in ("A", "B") else 256) if n_envs == 1 else config["n_steps"]
        if serving is not None:
            # 最后一个 Prefill 分块已输出首 token。短测按一条同步轨迹的决策数分配采样步。
            length = workload_config["train"][0]["decode_len"]
            stride = decode_interval(length)
            smoke_rollout = n_envs * max(2, 1 + (length - 1 + stride - 1)//stride)
            config["batch_size"] = smoke_rollout
        elif known_decode and environment in HARDWARE.values():
            # TP4 短测每路采一个完整参考批次，正式训练沿用 ppo.json。
            segments = segment_count(workload_config["train"][0]["decode_len"], refresh_cap)
            smoke_rollout = n_envs * segments * (len(OPERATORS) if args.variant in ("A", "B") else 1)
            config["batch_size"] = smoke_rollout
        config.update(total_timesteps=2 * smoke_rollout, n_steps=smoke_rollout,
                      eval_freq=smoke_rollout, checkpoint_freq=smoke_rollout)
    rollout_size = config["n_steps"]
    if n_envs < 1 or rollout_size % n_envs:
        raise ValueError(f"n_envs must be a positive divisor of the rollout size ({rollout_size})")
    config["n_steps"] = rollout_size // n_envs
    if args.variant in ("A", "B") and config["n_steps"] % len(OPERATORS):
        raise ValueError("A/B need a multiple of nine operator decisions per worker per rollout")
    if args.ent_coef is not None:
        config["ent_coef"] = args.ent_coef
    if args.total_timesteps is not None:
        config["total_timesteps"] = args.total_timesteps
    run_parameters = dict(config, n_envs=n_envs)
    if continuing:
        previous = json.loads((source / "ppo_config.json").read_text())
        previous["total_timesteps"] = run_parameters["total_timesteps"]
        if previous != run_parameters:
            raise ValueError("Continuation must preserve PPO parameters except the total budget")
        previous_workloads = json.loads((source / "workloads.json").read_text())
        for key in ("train", "heldout", "max_refresh_interval"):
            if previous_workloads.get(key) != workload_config.get(key):
                raise ValueError(f"Continuation changed workload setting: {key}")
        if config["total_timesteps"] <= source_summary["actual_timesteps"]:
            raise ValueError("Continuation needs a larger cumulative training budget")
    if state is not None and json.loads((out / "ppo_config.json").read_text()) != run_parameters:
        raise ValueError("Cannot resume this run with different PPO parameters")
    write_json(out / "ppo_config.json", run_parameters)
    write_json(out / "versions.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        **{name: version(name) for name in ("stable-baselines3", "gymnasium", "torch", "numpy", "tensorboard")},
    })
    write_json(out / "environment_config.json", environment_config)
    timeline_baseline = "pd" if model_heads else "all_npu"
    experiment = {
        "environment": environment,
        "variant": args.variant, "seed": args.seed,
        "model_heads": model_heads, "timeline_baseline": timeline_baseline,
        "reward_baseline": reward_baseline,
        "reward_assignment": reward_assignment, "record_token_times": True,
        "episode_unit": "synchronous batch" if workload_config else "single request",
    }
    if model_heads:
        experiment["model_id_order"] = list(model_order)
    if serving is not None:
        experiment["method"] = "RLPlace"
        experiment.update(episode_unit="arrival trace", serving=serving, requested_timesteps=config["total_timesteps"],
                          evaluation_interval_steps=config["eval_freq"], decision_unit=ServingEnv.decision_unit,
                          state_fields=STATE_FIELDS[args.variant], sampling=sampling,
                          mixed_refresh=mixed_refresh, mixed_rule=MIXED_RULE if mixed_refresh else None,
                          decode_interval=ServingEnv.interval_rule)
    elif known_decode:
        choices_per_segment = 1 if args.variant in SEGMENT_VARIANTS else len(OPERATORS)
        experiment.update(requested_timesteps=config["total_timesteps"], evaluation_interval_steps=config["eval_freq"],
                          episode_steps_by_workload={workload_key(w): segment_count(w["decode_len"], refresh_cap) * choices_per_segment
                                                     for w in workload_config["train"] + workload_config["heldout"]})
    else:
        experiment.update(episode_steps=episode_steps, requested_episodes=config["total_timesteps"] / episode_steps,
                          evaluation_episodes=config["eval_freq"] / episode_steps)
        if not workload_config:
            experiment.update(requested_requests=experiment["requested_episodes"],
                              evaluation_requests=experiment["evaluation_episodes"])
    write_json(out / "experiment.json", experiment)
    evaluator = make_evaluator(environment=environment)
    if workload_config:
        train_workloads = workload_config["train"]
        all_workloads = train_workloads + workload_config["heldout"]
        shapes = model_shapes(all_workloads)
        if model_heads and not shapes:
            raise ValueError("Model-head training requires model_variant in the workload configuration")
        evaluators = {name: (evaluator if name == evaluator.config["model_variant"]
                             else make_evaluator(name, environment=environment))
                      for name in shapes} if shapes else {None: evaluator}
        if shapes:
            write_json(out / "model_shapes.json", shapes)
        if args.fixed_baselines is not None:
            shared = json.loads(args.fixed_baselines.read_text())
            if (shared["environment"] != environment_config or shared["workloads"] != all_workloads
                    or shared.get("serving") != serving
                    or shared.get("max_refresh_interval") != refresh_cap
                    or shared.get("model_shapes", {}) != shapes):
                raise ValueError("Fixed baselines do not match this environment and workload set")
            comparisons = shared["baselines"]
        elif serving is not None:
            comparisons = {workload_key(w): serving_baselines(evaluators[w["model_variant"]], w, serving)
                           for w in all_workloads}
        else:
            comparisons = {workload_key(w): baselines(evaluators[w.get("model_variant")], None, 0, args.seed, w["prefill_len"], w["batch"],
                                                      w.get("decode_len", DECODE_LENGTH), refresh_cap) for w in all_workloads}
        check_pipeline_baselines(comparisons, serving)
        normalization = {key: values["all_npu"]["latency_s"] for key, values in comparisons.items()}
        reward_key = "prefill_npu_decode_pim" if reward_baseline == "pd" else "all_npu"
        reward_normalization = {key: values[reward_key]["latency_s"] for key, values in comparisons.items()}
        if serving is not None:
            normalization = reward_normalization
        eval_base = placement_env(evaluator, serving=serving, variant=args.variant, environment=environment,
                                  mixed_refresh=mixed_refresh,
                                  workloads=all_workloads, normalizations=normalization,
                                 max_refresh_interval=refresh_cap, evaluators=evaluators,
                                 reward_normalizations=reward_normalization, record_token_times=True,
                                 model_heads=model_heads)
        make_train_env = partial(placement_env, serving=serving, variant=args.variant, environment=environment,
                                 mixed_refresh=mixed_refresh,
                                 workloads=train_workloads,
                                 normalizations=normalization, max_refresh_interval=refresh_cap,
                                 checkpoint_episodes=timed_job, reward_normalizations=reward_normalization,
                                 model_heads=model_heads)
        write_json(out / "normalization.json", {"C_by_workload_s": normalization,
                   "source": ("cold all_npu full batch for each workload" if serving is None else
                              "warm serving trace" if serving.get("warm", True) else "cold serving trace"),
                   "reward_baseline": reward_baseline, "reward_C_by_workload_s": reward_normalization,
                   "timeline_baseline": timeline_baseline,
                   "timeline_C_by_workload_s": reward_normalization if model_heads else normalization})
    else:
        if reward_baseline != "all_npu":
            raise ValueError("PD reward requires a workload configuration")
        eval_base = PlacementEnv(evaluator, variant=args.variant, record_token_times=True)
        normalization = eval_base.normalization_s
        make_train_env = partial(PlacementEnv, environment=environment, normalization_s=normalization, variant=args.variant)
        comparisons = baselines(evaluator, normalization, 2 if args.smoke else 20, config["seed"])
        write_json(out / "normalization.json", {"C_s": normalization, "source": "cold all_npu full request"})
    info_keys = ("latency_s", "speedup", "workload", "prefill_len", "batch")
    if known_decode:
        info_keys += ("decode_len",)
    if workload_config and "model_variant" in train_workloads[0]:
        info_keys += ("model_variant",)
    if serving is not None:
        info_keys += ("weight_load_B", "forwards", "admission_deferrals", "prefill_decisions", "decode_decisions")
        info_keys += MIXED_METRICS
    if state is not None and "monitor_bytes" in state:
        with (out / "train.monitor.csv").open("r+b") as monitor:
            monitor.truncate(state["monitor_bytes"])
        (out / "progress.csv").write_bytes(state["progress"])
        (out / "eval/workloads.json").write_bytes(state["history"])
    eval_env = Monitor(eval_base, str(out / "eval.monitor.csv"), info_keywords=info_keys,
                       override_existing=state is None and not continuing)
    # 评估按指定轨迹 reset，没有采样环境编号。
    if sampling != "random":
        info_keys += ("env_rank", "local_episode")
    monitor_path = str(out / "train.monitor.csv")
    if n_envs == 1 and not timed_job:
        train_env = Monitor(make_train_env(evaluator=evaluator), monitor_path, info_keywords=info_keys)
    else:
        mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
        factories = ([partial(make_train_env, resume_episode=s) for s in state["episodes"]]
                     if state is not None else [make_train_env] * n_envs)
        if sampling != "random":
            factories = [partial(factory, decode_group=(args.seed, rank, n_envs), group_by=sampling)
                         for rank, factory in enumerate(factories)]
        workers = SubprocVecEnv(factories, start_method="forkserver")
        train_env = VecMonitor(workers, monitor_path if state is None and not continuing else None,
                               info_keywords=info_keys)
        if state is not None or continuing:
            train_env.results_writer = ResultsWriter(monitor_path, extra_keys=info_keys, override_existing=False)
    write_json(out / "baselines.json", comparisons)
    total_timesteps = config.pop("total_timesteps")
    eval_freq = config.pop("eval_freq")
    config.pop("checkpoint_freq")
    if continuing or state is not None:
        from .slurm_resume import restore_sampler, resume_logger
    if continuing:
        model_path = out / "recovery_model.zip" if checkpoint is not None else source / "last_model.zip"
        model = PPO.load(model_path, env=train_env, device="cpu")
        model.set_logger(resume_logger(out))
        sampler_seed = args.seed + model.num_timesteps
        train_env.seed(sampler_seed)
        with (out / "train.monitor.csv").open() as handle:
            train_env.t_start = json.loads(handle.readline()[1:])["t_start"]
        train_env.episode_count = source_summary["complete_episodes"]
        write_json(out / "continuation.json", {
            "source": str(source), "source_timesteps": model.num_timesteps,
            "source_training_epochs": model._n_updates, "target_timesteps": total_timesteps,
            "optimizer_preserved": True, "unfinished_batches_restarted": n_envs,
            "sampler_seed": sampler_seed, "action_rng": "native PPO.load seed initialization",
        })
    elif state is None:
        model = PPO(ModelHeadPolicy if model_heads else "MlpPolicy", train_env, verbose=1, **config)
        model.set_logger(configure(str(out), ["stdout", "csv", "tensorboard"]))
    else:
        model = PPO.load(resume_dir / "model.zip", env=train_env, device="cpu", force_reset=False)
        restore_sampler(model, train_env, state)
        model.set_logger(resume_logger(out))
    def assess(policy):
        return (evaluate_workloads(policy, eval_env, train_workloads, eval_workers) if workload_config else
                evaluate_policy(policy, eval_env))

    if state is None and not continuing:
        initial = assess(model)
        write_json(out / "initial_policy.json", initial, compact=True)
        model.save(out / "initial_model")
    else:
        initial = json.loads((out / "initial_policy.json").read_text())
    evaluation = (WorkloadEvalCallback(eval_env, train_workloads, out, eval_workers,
                                       resume=state is not None or continuing) if workload_config else
                  EvalCallback(eval_env, n_eval_episodes=1, eval_freq=1,
                               deterministic=True, best_model_save_path=str(out / "best"),
                               log_path=str(out / "eval")))
    checkpoints = CheckpointCallback(1, str(out / "checkpoints"), name_prefix="ppo")
    begin = time.perf_counter()
    previous_wall = state["wall"] if state is not None else 0
    if continuing:
        previous_wall = source_summary["training_wall_s"]
    periodic = AtEnvironmentSteps(eval_freq, [evaluation, checkpoints])
    periodic.complete_episodes = state["count"] if state is not None else 0
    if continuing:
        periodic.complete_episodes = source_summary["complete_episodes"]
    callbacks = [LatencyCallback(reward_assignment), periodic]
    if timed_job:
        from .slurm_resume import RequeueAtDeadline
        # 给当前 rollout、并行评估和安全重排留出时间；实际采样步数跨作业连续累计。
        deadline = int(os.environ["SLURM_JOB_END_TIME"]) - getattr(args, "requeue_margin_seconds", 6 * 3600)
        callbacks.append(RequeueAtDeadline(out, deadline, previous_wall))
    if model.num_timesteps < total_timesteps:
        model.learn(total_timesteps=total_timesteps - model.num_timesteps, callback=callbacks,
                    reset_num_timesteps=state is None and not continuing)
    # SB3 在下一轮采样后才 dump 上次更新的 loss；这里也落盘最后一次原生更新日志。
    model.logger.record("time/total_timesteps", model.num_timesteps)
    model.logger.dump(step=model.num_timesteps)
    model.save(out / "last_model")
    training_wall_s = previous_wall + time.perf_counter() - begin
    final = assess(model)
    best_path = out / "best/best_model.zip"
    final_only = getattr(args, "final_only", False)
    best = assess(PPO.load(best_path, device="cpu")) if best_path.exists() and not final_only else None
    budget_step = ((total_timesteps + n_envs - 1) // n_envs) * n_envs
    budget_path = out / "checkpoints" / f"ppo_{budget_step}_steps.zip"
    budget = assess(PPO.load(budget_path, device="cpu")) if budget_path.exists() and not final_only else None
    summary = {
        "variant": args.variant, "seed": args.seed,
        "model_heads": model_heads, "timeline_baseline": timeline_baseline,
        "reward_baseline": reward_baseline,
        "reward_assignment": reward_assignment,
        "final_only": final_only,
        "smoke": args.smoke, "requested_timesteps": total_timesteps,
        "actual_timesteps": model.num_timesteps, "n_envs": n_envs, "budget_checkpoint_step": budget_step,
        "rollouts": model.num_timesteps // rollout_size,
        "training_epochs": model._n_updates,
        "optimizer_steps": model._n_updates * int(np.ceil(rollout_size / config["batch_size"])),
        "policy_parameters": sum(p.numel() for p in model.policy.parameters()),
        "training_wall_s": training_wall_s,
        "env_steps_per_s": model.num_timesteps / training_wall_s,
        "normalization_s": normalization, "initial": initial, "final": final, "best": best,
        "budget": budget,
    }
    if serving is not None:
        summary["serving"] = serving
    if not known_decode:
        summary.update(episode_steps=episode_steps, requested_episodes=total_timesteps / episode_steps)
    if workload_config:
        import csv
        with (out / "train.monitor.csv").open() as handle:
            rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
        summary["normalization_by_workload_s"] = summary.pop("normalization_s")
        summary["reward_normalization_by_workload_s"] = reward_normalization
        summary["complete_episodes"] = len(rows)
        summary["unfinished_steps"] = model.num_timesteps - sum(int(row["l"]) for row in rows)
        if serving is not None:
            dynamic = {workload_key(w) for w in train_workloads if "requests" in w}
            summary["dynamic_completed_steps"] = sum(int(r["l"]) for r in rows if r["workload"] in dynamic)
            summary["mixed_decisions"] = sum(int(r["mixed_decisions"]) for r in rows)
            summary["mixed_forwards"] = sum(int(r["mixed_forwards"]) for r in rows)
            summary["max_mixed_reuse"] = max((int(r["max_mixed_reuse"]) for r in rows), default=0)
        summary["complete_requests"] = sum(int(row["batch"]) for row in rows)
        summary["workload_counts"] = {workload_key(w): sum(row["workload"] == workload_key(w) for row in rows)
                                      for w in train_workloads}
        if "model_variant" in train_workloads[0]:
            summary["model_episode_counts"] = {name: sum(row["model_variant"] == name for row in rows)
                                                for name in shapes}
        if workload_config["heldout"]:
            summary["generalization"] = evaluate_workloads(model, eval_env, workload_config["heldout"], eval_workers)
    else:
        per_env_completed, per_env_unfinished = divmod(model.num_timesteps // n_envs, episode_steps)
        completed, unfinished = per_env_completed * n_envs, per_env_unfinished * n_envs
        summary.update(requested_requests=total_timesteps / episode_steps, complete_requests=completed,
                       complete_episodes=completed, unfinished_steps=unfinished)
    write_json(out / "summary.json", summary, compact=True)
    from .plot import plot_run
    plot_run(out)
    if timed_job:
        pointer.unlink(missing_ok=True)
    train_env.close()
    eval_env.close()
    print(f"Saved run: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--variant", choices=("A", "B", *SEGMENT_VARIANTS, *STATE_FIELDS), default="A")
    parser.add_argument("--mixed-refresh", action="store_true",
                        help="Refresh on mixed phase/composition changes and after eight mixed forwards")
    parser.add_argument("--hidden-size", type=int, help="Width of both hidden layers in each actor and critic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling", choices=("random", "decode", "cost"), default="random",
                        help="Independent draws or synchronized groups by output length or estimated KV work")
    parser.add_argument("--smoke", action="store_true", help="Two short training rollouts for integration checks")
    parser.add_argument("--n-envs", type=int, default=1, help="Parallel CPU sampling environments sharing one PPO model")
    parser.add_argument("--ent-coef", type=float, help="Override the configured entropy coefficient")
    parser.add_argument("--total-timesteps", type=int, help="Override formal training budget")
    parser.add_argument("--hardware", choices=HARDWARE, help="Fast TP4 hardware (default system1_lut32)")
    parser.add_argument("--workloads", type=Path,
                        help="C7/C9 default: fast_qwen3_288.json or fast_scale_288.json, two short traces with --smoke")
    parser.add_argument("--fixed-baselines", type=Path, help="Reuse fixed-policy replays from the same environment and workloads")
    parser.add_argument("--reward-baseline", choices=("all_npu", "pd"), default="all_npu",
                        help="Reward denominator. Serving uses PD for both reward and elapsed time.")
    parser.add_argument("--model-heads", action="store_true",
                        help="Three model-routed actor/critic output heads; requires --reward-baseline pd")
    parser.add_argument("--reward-assignment", choices=("online", "operator"), default="operator",
                        help="A/B reward assignment; C/D retain their segment rewards")
    parser.add_argument("--slurm-resume", action="store_true", help="Continue the vectorized grid run across Slurm walltime limits")
    parser.add_argument("--requeue-margin-seconds", type=int, default=6 * 3600,
                        help="Reserve time for a full rollout, evaluation and checkpoint before the Slurm deadline")
    parser.add_argument("--final-only", action="store_true",
                        help="Keep periodic checkpoints but only replay Final after training")
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--continue-from", type=Path,
                              help="Continue a completed Final and its optimizer in a new output directory")
    continuation.add_argument("--recover-checkpoint", type=Path,
                              help="Recover completed PPO updates in a new directory; reinitialize sampling")
    args = parser.parse_args()
    if args.workloads is None and args.variant not in STATE_FIELDS:
        parser.error("Choose a Fast serving state or provide explicit --workloads")
    train(args)


if __name__ == "__main__":
    main()
