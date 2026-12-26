"""支持固定 64+64 请求和混合工况的 Gymnasium 环境；策略只选择算子放置。"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .execution import (
    DECODE_LENGTH, MODEL_FIELDS, MODEL_VARIANTS, QWEN3, OPERATORS, PROMPT_LENGTH,
    OperatorTiming, PrefixExecution, SharedPlacement, cold_snapshot, full_replay, make_evaluator, request_shape,
    model_shapes, segment_count, segment_tokens, workload_key,
)


ACTIVITY_VARIANTS = ("C8", "C22")
SEGMENT_VARIANTS = ("C", "D", *ACTIVITY_VARIANTS)


class PlacementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, evaluator=None, normalization_s=None, variant="A", *,
                 workloads=None, normalizations=None, max_refresh_interval=None, record_token_times=False,
                 checkpoint_episodes=False, resume_episode=None, evaluators=None, reward_normalizations=None,
                 reserved_decode_tokens=None, model_heads=False, environment=None):
        super().__init__()
        self.max_refresh_interval = max_refresh_interval
        self.record_token_times = record_token_times
        self.reserved_decode_tokens = reserved_decode_tokens
        self.model_heads = model_heads
        self.environment = environment
        self.checkpoint_episodes = checkpoint_episodes
        self.resume_episode = resume_episode
        self.workload_features = workloads is not None
        self.workloads = workloads if workloads is not None else [{"prefill_len": PROMPT_LENGTH, "batch": 1}]
        self.known_decode = "decode_len" in self.workloads[0]
        self.model_conditioned = "model_variant" in self.workloads[0]
        self.variant = variant
        self.segment_actions = variant in SEGMENT_VARIANTS
        self.activity_state = variant in ACTIVITY_VARIANTS
        if self.activity_state and not (model_heads and self.model_conditioned and self.known_decode):
            raise ValueError("C8/C22 require model heads and workloads with known decode lengths")
        self.enhanced = variant in ("B", "D")
        self.evaluators = evaluators if evaluators is not None else (
            {name: make_evaluator(name, environment=environment) for name in dict.fromkeys(w["model_variant"] for w in self.workloads)}
            if self.model_conditioned else {None: evaluator if evaluator is not None else make_evaluator(environment=environment)})
        shapes = model_shapes(self.workloads)
        head_order = QWEN3 if self.workloads[0].get("model_variant") in QWEN3 else MODEL_VARIANTS
        if not set(shapes).issubset(head_order) and (model_heads or set(shapes).intersection(QWEN3)):
            raise ValueError("Cannot mix legacy and Qwen3 workloads")
        self.model_observations = {name: ([head_order.index(name)] if model_heads else
                                        np.log1p([shape[field] for field in MODEL_FIELDS]))
                                   for name, shape in shapes.items()}
        for workload in self.workloads:
            limit = shapes.get(workload.get("model_variant"), {}).get("max_position_embeddings")
            if limit is not None and workload["prefill_len"] + workload["decode_len"] > limit:
                raise ValueError(f"工况超过模型声明的上下文上限：{workload_key(workload)}")
        self._select_model(self.workloads[0].get("model_variant"))
        self.normalizations = normalizations if normalizations is not None else {
            workload_key(w): (float(normalization_s) if normalization_s is not None else
                              full_replay(self.evaluators[w.get("model_variant")], [[0] * 9] * segment_count(w.get("decode_len", DECODE_LENGTH), max_refresh_interval),
                                          w["prefill_len"], w["batch"], w.get("decode_len", DECODE_LENGTH), max_refresh_interval).now)
            for w in self.workloads
        }
        self.workload = self.workloads[0]
        # 奖励分母独立于时间线输入缩放；PD 对照只改变奖励目标。
        self.reward_normalizations = self.normalizations if reward_normalizations is None else reward_normalizations
        self.normalization_s = self.normalizations[workload_key(self.workload)]
        self.action_space = spaces.MultiBinary(9) if self.segment_actions else spaces.Discrete(2)
        # 3 个设备绝对 timeline / C，2 维阶段 one-hot，decode 进度，9 维当前算子。
        # TP4 读一条 NPU 和四条 PIM 时间线，B/D 仍按设备类型汇总驻留比例。
        # System 2 改为四条 NPU 和四条 PIM 时间线，状态按实际设备数展开。
        self.device_count = len(self.evaluator.compiler.devices)
        n = self.device_count
        base_dimensions = {"A": n + 12, "B": 23, "C": n + 3, "D": 15,
                           "C8": n + 2, "C22": n + 16}[variant]
        model_dimensions = 1 if model_heads else len(MODEL_FIELDS)
        dimensions = base_dimensions + 2 * self.workload_features + int(self.known_decode) + model_dimensions * self.model_conditioned
        low = np.zeros(dimensions, dtype=np.float32)
        high = np.ones(dimensions, dtype=np.float32)
        if self.activity_state:
            high[0] = np.inf
            high[n + 1:n + 5] = np.inf  # KV 长度、输入长度、输出长度和 batch
        else:
            high[:1 if self.enhanced else n] = np.inf
            if variant == "B":
                low[15:base_dimensions] = -1
            if self.workload_features:
                high[base_dimensions:] = np.inf
        if model_heads:
            high[-1] = len(MODEL_VARIANTS) - 1
        self.observation_space = spaces.Box(
            low=low, high=high, dtype=np.float32)

    def _select_model(self, model_variant):
        self.evaluator = self.evaluators[model_variant]
        self.placement = SharedPlacement(self.evaluator)
        self.reward_owners = None if self.segment_actions else self.placement.reward_owners()
        # 只读取段开始的整类缓存；逐算子执行中的部分分片加载由动作前缀区分。
        if not self.enhanced and self.variant != "C22":
            return
        self.weight_operators = tuple(op for op in OPERATORS if op not in ("QK", "SV"))
        self.weight_groups = []
        for op in self.weight_operators:
            groups = [set() for _ in self.evaluator.compiler.shard_devices]
            for nid, node in self.evaluator.compiler.dag.nodes.items():
                if node.name.upper() == op:
                    _, shard = self.placement.rules[nid]
                    groups[shard].add(node.weight_id)
            self.weight_groups.append(groups)

    @property
    def phase(self):
        return "prefill" if self.segment == 0 else "decode"

    @property
    def decode_length(self):
        return self.workload.get("decode_len", DECODE_LENGTH)

    @property
    def episode_steps(self):
        return segment_count(self.decode_length, self.max_refresh_interval) * (1 if self.segment_actions else len(OPERATORS))

    def _observation(self):
        if self.activity_state:
            obs = [self.snapshot.now / self.reward_normalization_s, *self.prev_activity,
                   np.log1p(next(iter(self.snapshot.kv_written_tokens.values()))),
                   np.log1p(self.workload["prefill_len"]), np.log1p(self.decode_length),
                   np.log1p(self.workload["batch"])]
            if self.variant == "C22":
                obs.extend(self._read_segment_cache())
        elif self.enhanced:
            obs = [np.log1p(next(iter(self.snapshot.kv_written_tokens.values()))), *self.segment_cache]
            if self.variant == "B":
                obs.extend(self.choices.get(op, -1) for op in OPERATORS[:8])
        else:
            n = self.device_count
            obs = np.zeros(n + (3 if self.segment_actions else 12), dtype=np.float32)
            # 多头实验的时间线使用 PD 分母；全 NPU 分母继续用于 speedup 报告。
            timeline_scale = self.reward_normalization_s if self.model_heads else self.normalization_s
            obs[:n] = [self.snapshot.scheduler.avail[d] / timeline_scale
                       for d in self.evaluator.compiler.devices]
            obs[n + int(self.segment > 0)] = 1.0
            obs[n + 2] = self.decode_completed / self.decode_length
            if not self.segment_actions and self.steps < self.episode_steps:
                obs[n + 3 + self.operator_index] = 1.0
        if self.workload_features and not self.activity_state:
            obs = [*obs, np.log1p(self.workload["prefill_len"]), np.log1p(self.workload["batch"])]
            if self.known_decode:
                obs.append(np.log1p(self.decode_length))
        if self.model_conditioned:
            obs = [*obs, *self.model_observations[self.workload["model_variant"]]]
        return np.asarray(obs, dtype=np.float32)

    def _read_segment_cache(self):
        cache = self.snapshot.scheduler.buffer.device_cache
        flags = []
        for groups in self.weight_groups:
            # 每个权重分片只在对应的 NPU、PIM 上各统计一次。
            total = sum(map(len, groups))
            npu_hits = pim_hits = 0
            for (npu, pim), ids in zip(self.evaluator.compiler.shard_devices, groups):
                npu_hits += sum(wid in cache[npu].items for wid in ids)
                pim_hits += sum(wid in cache[pim].items for wid in ids)
            flags.append((npu_hits / total, pim_hits / total))
        return np.asarray(flags, dtype=np.float32).T.reshape(-1)

    def _start_segment(self):
        self.prefix = PrefixExecution(self.evaluator, self.snapshot, self.phase, self.workload["prefill_len"])
        if self.reward_owners is not None:
            self.snapshot.scheduler.operator_timing = OperatorTiming(self.reward_owners, self.snapshot.now)
        if self.enhanced:
            self.segment_cache = self._read_segment_cache()

    def reset(self, *, seed=None, options=None):
        if self.resume_episode is not None:
            state, self.resume_episode = self.resume_episode, None
            obs, info = self.reset(seed=seed, options={"workload": state["workload"]})
            self.np_random.bit_generator.state = state["rng"]
            for action in state["actions"]:
                obs, _, _, _, _ = self.step(np.asarray(action) if self.segment_actions else action)
            return obs, info
        super().reset(seed=seed)
        if options is not None and "workload" in options:
            self.workload = options["workload"]
        elif self.workload_features:
            self.workload = self.workloads[int(self.np_random.integers(len(self.workloads)))]
        self._select_model(self.workload.get("model_variant"))
        self.normalization_s = self.normalizations[workload_key(self.workload)]
        self.reward_normalization_s = self.reward_normalizations[workload_key(self.workload)]
        reservation = self.decode_length if self.reserved_decode_tokens is None else self.reserved_decode_tokens
        if reservation < self.decode_length:
            raise ValueError("public reserved_decode_tokens must cover decode_length")
        self.snapshot       = cold_snapshot(self.evaluator, self.workload["prefill_len"], self.workload["batch"], reservation)
        self.segment        = self.operator_index = self.decode_completed = self.steps = 0
        self.choices        = {}
        self.reward_horizon = 0.0
        if self.activity_state:
            self.prev_activity = (0.0,) * self.device_count
        if self.record_token_times:
            self.token_times = []
        if self.checkpoint_episodes:
            self.episode_actions = []
        self._start_segment()
        return self._observation(), {"normalization_s": self.normalization_s,
                                     "workload": workload_key(self.workload)}

    def step(self, action):
        if self.steps >= self.episode_steps:
            raise RuntimeError("Call reset after the episode terminates")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid placement action: {action}")
        if self.checkpoint_episodes:
            self.episode_actions.append(np.asarray(action).tolist())
        if self.segment_actions:
            return self._step_plan(action)
        self.choices[OPERATORS[self.operator_index]] = int(action)
        operator_rewards = None
        horizon                                      = self.prefix.advance(self.placement.partial(self.choices)) #推进执行
        self.steps += 1
        self.operator_index += 1
        if self.operator_index                       == len(OPERATORS): #一层结束之后的处理
            assert self.prefix.done
            if self.record_token_times:
                self.token_times.append(self.snapshot.now)
            if self.segment > 0:
                plan                                 = self.placement.plan([self.choices[op] for op in OPERATORS])
                # 当前 token 已通过前缀执行完成；其余最多 3 个 token 使用同一层间共享决策。
                # 上述为固定间隔 4 的旧设置。变长工况按本段的实际 token 数复用。
                tokens = segment_tokens(self.segment, self.decode_length, self.max_refresh_interval)
                for _ in range(tokens - 1):
                    self.evaluator.evaluate(self.snapshot, plan, "decode",
                                            request_shape(self.snapshot, "decode", self.workload["prefill_len"]), inplace=True)
                    if self.record_token_times:
                        self.token_times.append(self.snapshot.now)
                self.decode_completed += tokens
            horizon                                  = self.snapshot.now
            timing = self.snapshot.scheduler.operator_timing
            operator_rewards = [-seconds / self.reward_normalization_s for seconds in timing.seconds]
            self.segment += 1
            self.operator_index                      = 0
            self.choices                             = {}
            if self.steps < self.episode_steps:
                self._start_segment()

        return self._finish_step(horizon, operator_rewards)

    def sampling_state(self):
        return {"workload": self.workload, "rng": self.np_random.bit_generator.state,
                "actions": self.episode_actions}

    def _step_plan(self, actions):
        plan = self.placement.plan([int(a) for a in actions])
        phase = self.phase
        tokens = segment_tokens(self.segment, self.decode_length, self.max_refresh_interval)
        if self.activity_state:
            start = self.snapshot.now
            busy = dict.fromkeys(self.evaluator.compiler.devices, 0.0)
        for _ in range(tokens):
            result = self.evaluator.evaluate(self.snapshot, plan, phase,
                                             request_shape(self.snapshot, phase, self.workload["prefill_len"]), inplace=True)
            if self.activity_state:
                # 同设备任务串行，跨设备可重叠。逐 token 累加整段的设备任务，不计独立 COMM。
                for task in result.schedule:
                    if task.device != "COMM":
                        busy[task.device] += task.finish - task.start
            if self.record_token_times:
                self.token_times.append(self.snapshot.now)
        if self.activity_state:
            duration = self.snapshot.now - start
            self.prev_activity = tuple(seconds / duration for seconds in busy.values())
        if phase == "decode":
            self.decode_completed += tokens
        self.steps += 1
        self.segment += 1
        if self.steps < self.episode_steps:
            self._start_segment()
        return self._finish_step(self.snapshot.now)

    def _finish_step(self, horizon, operator_rewards=None):
        # 包括 host 和链路预留的总时间上界；并行工作未延长上界时 reward 可以为 0。
        reward = -(horizon - self.reward_horizon) / self.reward_normalization_s
        self.reward_horizon = horizon
        terminated = self.steps == self.episode_steps
        info = {"simulated_time_s": horizon, "decode_completed": self.decode_completed,
                "workload": workload_key(self.workload), "prefill_len": self.workload["prefill_len"],
                "batch": self.workload["batch"]}
        if self.known_decode:
            info["decode_len"] = self.decode_length
        if self.model_conditioned:
            info["model_variant"] = self.workload["model_variant"]
        if operator_rewards is not None:
            # Gym 标量供 Monitor 累计整批耗时，PPO 在计算 GAE 之前使用九个动作各自的奖励。
            info["operator_rewards"] = operator_rewards
        if terminated:
            info.update(latency_s=self.snapshot.now,
                        speedup=self.normalization_s / self.snapshot.now)
        return self._observation(), float(reward), terminated, False, info
