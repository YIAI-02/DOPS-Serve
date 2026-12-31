"""一条到达轨迹为一个 episode；每次放置前由 RequestScheduler 选择真实候选行。"""
import os
from collections import Counter
from math import gcd
from statistics import mean

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..execution import OPERATORS, QWEN3, SCALE_MODELS, make_evaluator, workload_key
from .forward import Forward
from .pipeline import Pipeline
from .batch_queue import require_native
from .memory_manager import CapacityError, MemoryManager
from .native_kv import NativeMemoryManager, NeedsMigration
from .request_scheduler import Request, RequestScheduler, Row


C7_FIELDS = ("npu_busy", "pim_busy", "log1p_kv_mean",
             "log1p_prefill_len", "log1p_decode_len", "log1p_batch", "is_decode")
C9_FIELDS = C7_FIELDS + ("npu_memory_fraction", "pim_memory_fraction")
BATCH_FIELDS = ("log1p_scheduled_prefill_tokens", "log1p_scheduled_decode_requests")
STATE_FIELDS = {
    "C7": C7_FIELDS,
    "C9": C9_FIELDS,
    "C7_plus2": C7_FIELDS + BATCH_FIELDS,
    "C9_plus2": C9_FIELDS + BATCH_FIELDS,
}
MIXED_RULE = dict(prefill_delta=64, max_forwards=8)
MIXED_METRICS = ("mixed_decisions", "mixed_forwards", "max_mixed_reuse", "mixed_cycles",
                 "mixed_128_1_decisions", "mixed_enter", "mixed_exit", "mixed_prefill_change",
                 "mixed_decode_change", "mixed_limit", "composition_retries")


def requests(workload):
    if "requests" in workload:
        return [Request(**r) for r in workload["requests"]]
    return [Request(str(i), 0, workload["prefill_len"], workload["decode_len"])
            for i in range(workload["batch"])]


def decode_interval(decode_length):
    return min(256, (decode_length + 15) // 16)


def sampling_groups(workloads, n_envs, group_by):
    if group_by == "decode":
        groups = {}
        for i, w in enumerate(workloads):
            groups.setdefault(w["decode_len"], {}).setdefault(w["model_variant"], []).append(i)
        return list(groups.values())

    # 同一模型内按 Decode 阶段累计访问的 KV 行数排序。只用于分组，不改奖励或仿真。
    def cost(i):
        w = workloads[i]
        d = w["decode_len"] - 1
        return w["batch"] * d * (2 * w["prefill_len"] + d + 1) // 2

    models = {}
    for i, w in enumerate(workloads):
        models.setdefault(w["model_variant"], []).append(i)
    if len({len(ids) for ids in models.values()}) != 1:
        raise ValueError("Cost groups require the same number of workloads per model")
    # 432 个工况、128 路时分三档，每档每个模型 48 个工况。
    # 当前两模型网格有 288 个工况，64 路分四档，每档每个模型 36 个工况。
    groups = [{} for _ in range(max(1, len(workloads) // n_envs))]
    for model, ids in models.items():
        for group, part in zip(groups, np.array_split(sorted(ids, key=cost), len(groups))):
            group[model] = part
    return groups


def decode_group_indices(workloads, seed, episode, n_envs, group_by="decode"):
    """同一次 reset 共用一批工况。各进程只按自己的环境编号取一项。"""
    groups = sampling_groups(workloads, n_envs, group_by)
    # 每轮独立打乱长度顺序，选择与进程完成先后无关。
    turn, slot = divmod(episode, len(groups))
    order = np.random.default_rng([seed, turn])
    group = order.permutation(len(groups))[slot]
    models = groups[group]

    # 各模型内部洗牌后交错排列。72 取 64 时每 9 轮重新洗牌，每个工况恰好出现 8 次。
    size = sum(map(len, models.values()))
    cycle = turn // (size // gcd(size, n_envs))
    rng = np.random.default_rng([seed, cycle, int(group), 1])
    rows = np.stack([rng.permutation(ids) for ids in models.values()])
    rng.shuffle(rows)
    indices = rows.T.ravel().take(turn * n_envs + np.arange(n_envs), mode="wrap")
    return order.permutation(indices)


def prepare_workloads(spec):
    if spec.get("serving") is None:
        raise ValueError("Fast workloads require a serving configuration")
    if spec.get("max_refresh_interval") is not None:
        raise ValueError("Serving uses a length-dependent Decode interval. Omit max_refresh_interval")
    seen = set()
    for w in spec["train"] + spec["heldout"]:
        if w.get("model_variant") not in (*QWEN3, *SCALE_MODELS):
            raise ValueError("Expected Qwen3-4B/14B, Mistral Large 2 123B or Llama 3.1 405B")
        if "requests" in w:
            # 仅用于日志、负载排序和分组，不用最大值补齐输入或预留 KV。
            trace = requests(w)
            if not w.get("trace_id") or not trace:
                raise ValueError("A serving trace needs a trace_id and at least one request")
            w.update(batch=len(trace), prefill_len=max(r.input_length for r in trace),
                     decode_len=max(r.output_length for r in trace))
        key = workload_key(w)
        if key in seen:
            raise ValueError(f"Repeated serving workload {key}")
        seen.add(key)


def prime(forward):
    """两侧各执行一条最小请求。用真实 LRU 建立快照，容量不足时只留下实际驻留部分。"""
    memory = MemoryManager(forward.hw)
    now = 0
    for side in (0, 1):
        tl = forward.execute([Row("warmup", 0, 1, True)], [side]*9, memory, now, set())
        memory.finish({"warmup"})
        now = tl.end
    return memory, now


class ServingEnv(gym.Env):
    max_refresh_interval = None
    decision_unit = "prefill or decode segment"
    interval_rule = "min(256, ceil(D/16))"

    def __init__(self, evaluator=None, *, variant, workloads, environment, serving, normalizations,
                 reward_normalizations, model_heads=True, evaluators=None, record_token_times=False,
                 max_refresh_interval=None, checkpoint_episodes=False, resume_episode=None, decode_group=None,
                 group_by="decode", mixed_refresh=False):
        if not model_heads or variant not in STATE_FIELDS or max_refresh_interval is not None:
            raise ValueError("Serving requires a registered state with model heads and no max_refresh_interval")
        self.variant, self.environment, self.workloads = variant, environment, workloads
        self.serving, self.model_heads = serving, model_heads
        self.pp = serving.get("pipeline")
        if self.pp and not serving.get("warm", True):
            raise ValueError("RLPlace PP requires two-sided warmup")
        self.record_token_times = record_token_times
        self.normalizations, self.reward_normalizations = normalizations, reward_normalizations
        self.checkpoint_episodes, self.resume_episode = checkpoint_episodes, resume_episode
        self.decode_group, self.next_episode = decode_group, 0
        self.group_by = group_by
        self.mixed_refresh = mixed_refresh
        self.forwards, self.initial = {}, {}
        self.model_order = SCALE_MODELS if workloads[0]["model_variant"] in SCALE_MODELS else QWEN3
        for name in dict.fromkeys(w["model_variant"] for w in workloads):
            ev = evaluators[name] if evaluators is not None else make_evaluator(name, environment=environment)
            f = self.forwards[name] = Forward(ev)
            if self.pp and f.hw.stages != 4:
                raise ValueError("Pipeline scheduling is for System 2 scale PP4 only")
            if f.hw.layers_per_stage:
                f.validate_pipeline(workloads, serving)
            self.initial[name] = prime(f) if serving.get("warm", True) else (MemoryManager(f.hw), 0)
        self.action_space = spaces.MultiBinary(len(OPERATORS))
        self.observation_space = spaces.Box(0, np.inf, (len(STATE_FIELDS[variant]) + 1,), np.float32)

    def _select(self):
        self.start = max(self.now, self.scheduler.pending[0].arrival_ms*1000)
        self.rows = self.scheduler.select(self.start)

    def _observation(self):
        # 只观测已完成的忙率和当前候选。模型编号只用于训练时选头。
        # 统计已到达、未完成的请求，包含暂时被 token 预算挡住的行。
        # 同步批次使用每条请求的完整输入和目标输出长度，异长批次取当前最大值。
        active = [r for r in self.scheduler.pending if r.arrival_ms*1000 <= self.start]
        history = sum(self.scheduler.history[r.request_id] for r in active)
        state = list(self.busy)
        state.extend(np.log1p([history / len(active) if active else 0,
                               max((r.input_length for r in active), default=0),
                               max((r.output_length for r in active), default=0), len(active)]))
        state.append(int(bool(self.rows) and self._policy_decode()))
        if self.variant in ("C9", "C9_plus2"):
            # 无 PP 时沿用下述计算。PP4 按各段当前事件的物理状态累加分子和分母。
            # 上一个 forward 的 workspace 已经释放。两侧分别按单 rank 的容量计算。
            state.extend(used / capacity for used, capacity in zip(self.memory.used, self.memory.capacity))
        if self.variant in ("C7_plus2", "C9_plus2"):
            state.extend(np.log1p(self._batch_composition()))
        state.append(self.model_order.index(self.name))
        return np.asarray(state, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if self.resume_episode is not None:
            state, self.resume_episode = self.resume_episode, None
            obs, info = self.reset(seed=seed, options={"workload":state["workload"]})
            self.np_random.bit_generator.state = state["rng"]
            self.next_episode = state["next_episode"]
            for action in state["actions"]:
                obs, _, _, _, _ = self.step(action)
            return obs, info
        super().reset(seed=seed)
        if options and "workload" in options:
            self.workload = options["workload"]
        elif self.decode_group is not None:
            group_seed, rank, n_envs = self.decode_group
            indices = decode_group_indices(self.workloads, group_seed, self.next_episode, n_envs, self.group_by)
            self.workload = self.workloads[indices[rank]]
            self.next_episode += 1
        else:
            self.workload = self.workloads[int(self.np_random.integers(len(self.workloads)))]
        self.name = self.workload["model_variant"]
        self.forward = self.forwards[self.name]
        key = workload_key(self.workload)
        self.reward_normalization_s = self.reward_normalizations[key]
        trace = requests(self.workload)
        self.inputs = {r.request_id:r.input_length for r in trace}
        self.outputs = {r.request_id:r.output_length for r in trace}
        self.prefill_decisions = self.decode_decisions = 0
        self.mixed = Counter()
        self.phase = self.previous_phase = None
        self.trigger = "initial"
        template, self.warmup_us = self.initial[self.name]
        # 不能只 reset_state：设备/链路时钟、权重缓存和 KV 都必须回到未执行过的状态。
        opts = options or {}
        self.pd = opts.get("pd", False)
        if self.pp:
            native = os.environ.get("DOPS_PP4_LIB") if self.environment == "configs/system2_scale.json" else None
            self.pipe = Pipeline(self.forward, template, trace, self.serving,
                                 pd=self.pd, native=native,
                                 plan=opts.get("plan"), record=opts.get("record", False))
            self.scheduler = self.pipe.q
            self.memory = self.pipe
            self.decision_log = []
        else:
            self.scheduler = RequestScheduler(trace, **{k:v for k,v in self.serving.items() if k != "warm"})
            native = os.environ.get("DOPS_1N4P_KV_LIB")
            if native and self.environment == "configs/system2_lut32.json":
                self.memory = NativeMemoryManager.start(template, trace, self.forward.shape.layer_num, native)
            else:
                self.memory = template.fork()
            self.memory.peak = self.memory.used.copy()
        self.origin = self.now = self.scheduler.pending[0].arrival_ms*1000
        self.busy = [0., 0.]
        self.traffic, self.counts = Counter(), Counter()
        self.episode_actions = []
        if self.pp:
            self.traffic = self.pipe.traffic
            self._next_job()
        else:
            self._select()
        return self._observation(), {"warmup_us":self.warmup_us, "workload":key}

    def sampling_state(self):
        return dict(workload=self.workload, rng=self.np_random.bit_generator.state,
                    actions=self.episode_actions, next_episode=self.next_episode)

    @property
    def elapsed_s(self):
        return (self.now - self.origin)*1e-6

    def decoding(self):
        return {r.request_id for r in self.rows if r.history >= self.inputs[r.request_id]}

    def _batch_composition(self):
        # 按本次候选行统计。最后一块输入也会产出 token，不能按 output 判断 Decode。
        decode = self.decoding()
        return sum(r.tokens for r in self.rows if r.request_id not in decode), len(decode)

    def _segment_advance(self, bits):
        # _advance 成功后会选下一批。先保存候选，缩批重试成功后才记一次提交。
        batch = self._batch_composition()
        result = self._advance(bits)
        if not result:
            self.retry_from = self.retry_from or batch
            return result
        if self.retry_from is not None:
            if self.retry_from != batch:
                self.retries.append((self.retry_from, batch))
                self.mixed["composition_retries"] += 1
            self.retry_from = None
        if self.first_submitted is None:
            self.first_submitted = batch
        p, d = batch
        phase = "mixed" if p and d else "prefill" if p else "decode"
        if phase != self.phase:
            if (self.previous_phase, self.phase, phase) == ("decode", "mixed", "decode"):
                self.mixed["mixed_cycles"] += 1
            self.previous_phase, self.phase = self.phase, phase
        if phase == "mixed":
            self.segment_mixed += 1
            self.mixed["mixed_forwards"] += 1
            self.mixed["max_mixed_reuse"] = max(self.mixed["max_mixed_reuse"], self.segment_mixed)
        return result

    def _mixed_trigger(self):
        if not self.mixed_refresh or not self.rows:
            return None
        p, d = self._batch_composition()
        if self.phase != "mixed":
            return "mixed_enter" if p and d else None
        if not p or not d:
            return "mixed_exit"
        # 以本次取动作时的组成为参照，小幅变化可以累计。
        p0, d0 = self.decision_batch
        if d != d0:
            return "mixed_decode_change"
        if abs(p-p0) >= MIXED_RULE["prefill_delta"]:
            return "mixed_prefill_change"
        if self.segment_mixed >= MIXED_RULE["max_forwards"]:
            return "mixed_limit"
        return None

    def _decode_only(self):
        return all(r.history >= self.inputs[r.request_id] for r in self.rows)

    def _policy_decode(self):
        return self._decode_only() and (not self.pp or not self.scheduler.has_prompt())

    def _next_job(self):
        self.rows = self.pipe.next_rows()
        self.start = self.now = self.scheduler.now
        if not self.rows:
            for memory in self.pipe._projected:
                self.counts.update(memory.stats)
            self.counts["admission_deferrals"] = self.scheduler.deferred

    def _advance(self, bits):
        """尝试一次 forward。PPO 和固定基线分别控制何时换动作。"""
        if self.pp:
            if not self.pipe.submit(self.rows,bits):
                return False
            self.counts["forwards"] += 1
            self._next_job()
            return True
        # 仅在一个完整 forward 开始时应用自回归边界；每个 RL step 不加 barrier。
        attempt = self.memory.fork()
        try:
            action = None if self.pd and self.forward.hw.stages == 1 else bits
            tl = self.forward.execute(self.rows, action, attempt, self.start, self.decoding())
        except NeedsMigration:
            # 只转换上一次已提交的状态。迁移、缩批和重试统一由原版执行，失败尝试不计费。
            self.memory = self.memory.as_python()
            return self._advance(bits)
        except CapacityError:
            if len(self.rows) == 1:
                raise
            # 回滚整个尝试，缩批后重新取策略动作。没有提交的时间、KV 和传输均不计费。
            self.rows.pop()
            self.counts["admission_deferrals"] += 1
            return False

        self.memory = attempt
        self.counts.update(attempt.stats)
        self.counts["forwards"] += 1
        self.traffic.update(tl.bytes)
        self.now = tl.end
        # 微批末段完成时就能产生 token。整次 forward 成功后一次提交，失败仍整体回滚。
        finished = set()
        for part, end in tl.completions or [(self.rows, self.now)]:
            finished.update(self.scheduler.complete(part, end))
        self.memory.finish(finished)
        if self.scheduler.pending:
            self._select()
        else:
            self.rows = []
        return tl

    def _pipeline_segment(self, bits):
        q = self.scheduler
        start, before = self.now, self.pipe.busy_until_now()
        pure = self._policy_decode()
        anchors = {}
        if pure:
            self.decode_decisions += 1
            interval = decode_interval(max(self.outputs[r.request_id] for r in self.rows))
        else:
            self.prefill_decisions += 1
            interval = None
        decision = dict(start_us=start, first=q.issued, trigger=self.trigger, decode=pure,
                        action=tuple(bits), interval=interval, inflight=len(q.flights))
        progress = 0
        while self.rows:
            if self._policy_decode() != pure:
                self.trigger = "phase"
                break
            # 从本段每个请求首次纯 Decode 时的已完成历史计数。任一请求即将发第 K+1 步时刷新。
            # 每个请求独立计数，拆批不会使刷新变快。没有成功提交的行不推进计数。
            fresh = [r for r in self.rows if r.request_id not in q.rebuild] if pure else []
            if pure and any(r.history-anchors.get(r.request_id,r.history) >= interval for r in fresh):
                self.trigger = "interval"
                break
            if not self._segment_advance(bits):
                continue
            if pure:
                for row in fresh:
                    base = anchors.setdefault(row.request_id, row.history)
                    progress = max(progress, row.history-base+1)
            reason = self._mixed_trigger()
            if reason:
                self.trigger = reason
                break
        duration = self.now-start
        hw = self.forward.hw
        self.busy = [(t-before[s])/(duration*hw.stages*len(hw.devices(s))) if duration else 0.
                     for s,t in enumerate(self.pipe.busy_until_now())]
        decision.update(stop_us=self.now, progress=progress, submitted=q.issued-decision["first"],
                        next=self.trigger if self.rows else "drained")
        self.decision_log.append(decision)

    def step(self, action):
        bits = [int(x) for x in action]
        self.decision_batch = self._batch_composition()
        self.first_submitted = self.retry_from = None
        self.retries = []
        self.segment_mixed = 0
        self.decision_reason = self.trigger
        if self.trigger.startswith("mixed_"):
            self.mixed[self.trigger] += 1
        if all(self.decision_batch):
            self.mixed["mixed_decisions"] += 1
            if self.decision_batch == (128, 1):
                self.mixed["mixed_128_1_decisions"] += 1
        if self.checkpoint_episodes:
            self.episode_actions.append(bits)
        start = self.now
        if self.pp:
            self._pipeline_segment(bits)
            return self._step_result(start)
        decode = self._decode_only()
        if decode:
            self.decode_decisions += 1
            # 不读取尚未到达的请求。异长批次按本段开始时参与 Decode 的最长输出计算。
            interval = decode_interval(max(self.outputs[r.request_id] for r in self.rows))
        else:
            self.prefill_decisions += 1

        # 关闭混批刷新时保留原规则。
        # 混合批次仍含 Prefill，整批沿用该段动作。切换阶段时先把新候选交给 PPO。
        forwards = 0
        busy_us = [0., 0.]
        hw = self.forward.hw
        while True:
            tl = self._segment_advance(bits)
            if not tl:
                # 缩批后取回本段的动作重试，不重复采样，也不消耗 Decode 间隔。
                continue
            # 同侧 TP 分片取均值。跨 forward 按实际忙时累加，失败的尝试不计入。
            for side, ranks in enumerate((hw.npus, hw.pims)):
                busy_us[side] += sum(tl.busy[d] for d in ranks) / len(ranks)
            forwards += 1
            if not self.rows:
                break
            reason = self._mixed_trigger()
            if reason or self._decode_only() != decode:
                self.trigger = reason or "phase"
                break
            if decode and forwards == interval:
                self.trigger = "interval"
                break

        # 时间仍用整条轨迹 PD 做归一化。其余负载字段与 Het-Infer 的候选行语义一致。
        duration = self.now - start
        self.busy = [us / (duration * hw.stages) for us in busy_us]
        return self._step_result(start)

    def _step_result(self, start):
        duration = self.now-start
        reward = -duration*1e-6 / self.reward_normalization_s
        done = not self.scheduler.pending
        info = dict(trigger=self.decision_reason, scheduled_prefill_tokens=self.decision_batch[0],
                    scheduled_decode_requests=self.decision_batch[1], submitted_batch=self.first_submitted,
                    batch_retries=self.retries)
        if self.pp:
            info["segment"] = self.decision_log[-1]
        if done:
            info.update({key:self.mixed[key] for key in MIXED_METRICS})
            if self.decode_group is not None:
                info.update(env_rank=self.decode_group[1], local_episode=self.next_episode-1)
            info.update(workload=workload_key(self.workload), model_variant=self.name,
                        batch=self.workload["batch"], prefill_len=self.workload["prefill_len"],
                        decode_len=self.workload["decode_len"], latency_s=self.elapsed_s,
                        speedup=self.reward_normalization_s/self.elapsed_s,
                        weight_load_B=self.traffic["weight"], forwards=self.counts["forwards"],
                        prefill_decisions=self.prefill_decisions, decode_decisions=self.decode_decisions,
                        admission_deferrals=self.counts["admission_deferrals"])
        return self._observation(), reward, done, False, info

    def metrics(self):
        results = self.scheduler.results
        tpot = [r["tpot_us"] for r in results if r["tpot_us"] is not None]
        return dict(**(self.pipe.metrics() if self.pp else {}), ttft_s=mean(r["ttft_us"] for r in results)*1e-6,
                    tpot_s=mean(tpot)*1e-6 if tpot else None,
                    e2e_s=mean(r["e2e_us"] for r in results)*1e-6,
                    output_tokens_per_s=sum(r["outputs"] for r in results)/self.elapsed_s,
                    warmup_s=self.warmup_us*1e-6, weight_load_B=self.traffic["weight"],
                    traffic_B=dict(self.traffic), cache_stats=dict(self.counts),
                    peak_bytes_per_rank=self.memory.peak, stages=self.forward.hw.stages)


def check_pipeline_baselines(baselines, serving):
    if serving is None:
        return
    if not serving.get("pipeline"):
        for row in baselines.values():
            pd = row["prefill_npu_decode_pim"]
            if (pd.get("stages") != 1 or pd.get("phase_split") is not False
                    or pd.get("pd_execution") != "same_batch" or not pd["latency_s"] > 0):
                raise ValueError("Regenerate 1N4P baselines with same-batch PD")
        return
    require_native(serving)
    for row in baselines.values():
        for key in ("all_npu","all_pim","prefill_npu_decode_pim"):
            entry = row[key]
            if (entry.get("scheduler") != serving["pipeline"] or entry.get("stages") != 4
                    or entry.get("phase_split") is not False
                    or (key=="prefill_npu_decode_pim" and entry.get("pd_execution")!="same_batch")
                    or not entry.get("microbatches") or entry["latency_s"] <= 0):
                raise ValueError("Regenerate PP4 baselines for the current scheduler and phase policy")


def serving_baselines(evaluator, workload, serving, *, pd_only=False):
    key = workload_key(workload)
    env = ServingEnv(variant="C7", workloads=[workload], environment=None, serving=serving,
                     evaluators={workload["model_variant"]:evaluator},
                     normalizations={key:1.}, reward_normalizations={key:1.})
    result = {}
    for name, fixed in (("all_npu", 0), ("all_pim", 1), ("prefill_npu_decode_pim", None)):
        if pd_only and fixed is not None:
            continue
        env.reset(options={"pd":fixed is None})
        while env.rows:
            # PP4 的 PD 在执行层按请求分配，外层不再拆分或决定整个批次的设备。
            # 1N4P 同样只提交一次。以下拆批逻辑只用于旧的多段批内回放。
            side = fixed if fixed is not None else 0
            if fixed is None and not env.pp and env.forward.hw.stages > 1:
                # PD 对混合候选先跑 Decode，再提交同批 Prefill，两次都计费。
                dec = env.decoding()
                if dec and len(dec) < len(env.rows):
                    rest, env.rows = env.rows[len(dec):], env.rows[:len(dec)]
                    if env._advance([1]*9):
                        env.rows, env.start = rest, env.now
                    continue
                side = int(bool(dec))
            env._advance([side]*9)
        result[name] = dict(latency_s=env.elapsed_s, **env.metrics())
        if env.pp:
            result[name].update(scheduler=dict(env.pp),phase_split=env.scheduler.legacy_split)
        if fixed is None and (env.forward.hw.stages == 1 or (env.pp and not env.scheduler.legacy_split)):
            result[name].update(pd_execution="same_batch", phase_split=False)
    pd_s = result["prefill_npu_decode_pim"]["latency_s"]
    for row in result.values():
        row.update(reward=-row["latency_s"]/pd_s, speedup=pd_s/row["latency_s"])
    env.close()
    return result
