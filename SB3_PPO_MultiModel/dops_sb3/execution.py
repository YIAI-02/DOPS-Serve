"""九类决策展开，以及复用原后端内核的可暂停执行器。"""
import json
from pathlib import Path

from .timing.placement_evaluator import FixedPlacementEvaluator, RequestShape

ROOT = Path(__file__).resolve().parents[1]
OPERATORS = ("Q", "K", "V", "QK", "SV", "O", "FFN_W1", "FFN_W3", "FFN_W2")
REQUEST_ID = "single_request"
PROMPT_LENGTH = 64
DECODE_LENGTH = 64
REFRESH_TOKENS = 4
MODEL_FIELDS = ("layer_num", "hidden_dim", "intermediate_dim", "q_head_num", "kv_head_num")
MODEL_VARIANTS = ("1.8b", "7b", "14b")
QWEN3 = ("qwen3-4b", "qwen3-14b")
SCALE_MODELS = ("123b", "405b")
HARDWARE = {name: f"configs/{name}.json" for name in ("system1_lut32", "system2_lut32", "system2_scale")}
DEFAULT_ENV = HARDWARE["system1_lut32"]


def environment_path(hardware=None, model_variant=None):
    # 旧三模型只能沿用原 TP2 配置，1.8B 仅有两个 KV 头。
    if hardware == "system2_scale":
        if model_variant not in (None, *SCALE_MODELS):
            raise ValueError("The 8N16P profile requires Mistral Large 2 123B or Llama 3.1 405B")
        return HARDWARE[hardware]
    if model_variant is not None and model_variant not in QWEN3:
        raise ValueError("Use qwen3-4b or qwen3-14b for System 1/2")
    return DEFAULT_ENV if hardware is None else HARDWARE[hardware]


def refresh_stride(decode_length, max_refresh_interval=None):
    if max_refresh_interval is None:
        return REFRESH_TOKENS
    return min(max_refresh_interval, (decode_length + 15) // 16)


def segment_count(decode_length, max_refresh_interval=None):
    stride = refresh_stride(decode_length, max_refresh_interval)
    return 1 + (decode_length + stride - 1) // stride


def segment_tokens(segment, decode_length, max_refresh_interval=None):
    if segment == 0:
        return 1
    stride = refresh_stride(decode_length, max_refresh_interval)
    return min(stride, decode_length - (segment - 1) * stride)


SEGMENTS = segment_count(DECODE_LENGTH)
EPISODE_STEPS = SEGMENTS * len(OPERATORS)


def make_evaluator(model_variant=None, *, environment=None, workload=None):
    path = ROOT / (environment or environment_path(model_variant=model_variant))
    return FixedPlacementEvaluator(ROOT / "backend", path,
                                   model_variant=model_variant, workload=workload)


def model_name(variant):
    if variant == "123b":
        return "mistral_123b"
    if variant == "405b":
        return "llama_405b"
    return variant if variant in QWEN3 else f"qwen_{variant}"


def model_shapes(workloads):
    return {variant: json.loads((ROOT / "backend/configs" / f"{model_name(variant)}_shape.json").read_text())
            for variant in dict.fromkeys(w["model_variant"] for w in workloads if "model_variant" in w)}


def ensure_new_output(path):
    path = Path(path).resolve()
    single_model = ROOT.with_name(ROOT.name.removesuffix("_MultiModel").removesuffix("_MultiHead"))
    if path.is_relative_to(single_model):
        raise ValueError(f"单模型目录已保留，三模型输出不能写入：{path}")
    return path


def workload_key(workload):
    if "trace_id" in workload:
        return f"{workload['model_variant']}_trace_{workload['trace_id']}"
    key = f"p{workload['prefill_len']}_b{workload['batch']}"
    if "decode_len" in workload:
        key = f"{key}_d{workload['decode_len']}"
    variant = workload.get("model_variant")
    return f"{model_name(variant)}_{key}" if variant else key


def cold_snapshot(evaluator, prompt_length=PROMPT_LENGTH, batch=1, decode_length=DECODE_LENGTH):
    # 不能只 reset_state：设备/链路时钟、权重缓存和 KV 都必须回到未执行过的状态。
    snapshot = evaluator.initial.clone()
    for index in range(batch):
        request_id = REQUEST_ID if batch == 1 else f"request_{index}"
        evaluator.reserve(snapshot, request_id, prompt_length, decode_length)
    return snapshot


def request_shape(snapshot, phase, prompt_length=PROMPT_LENGTH):
    return tuple(RequestShape(request_id, prompt_length if phase == "prefill" else 1, kv_len)
                 for request_id, kv_len in snapshot.kv_written_tokens.items())


class SharedPlacement:
    def __init__(self, evaluator):
        self.compiler = evaluator.compiler
        self.npu = self.compiler.npus[0]
        self.rules = {}
        for nid in self.compiler.node_ids:
            node = self.compiler.dag.nodes[nid]
            op = node.name.upper()
            shard = int(node.attrs.get("head_shard", node.attrs.get("ffn_shard", 0)))
            if op in OPERATORS:
                source = op
            elif op == "LM_HEAD":
                source = "FFN_W2"
            elif op == "SOFTMAX":
                source = "QK"
            elif op == "SWIGLU":
                source = "FFN_W1"
            elif nid.endswith("_Add1") or nid.endswith("_LN2"):
                source, shard = "O", 0
            elif nid.endswith("_Add2") or op == "LN":
                source, shard = "FFN_W2", 0
            else:
                raise ValueError(f"Unspecified follower: {nid}")
            self.rules[nid] = (source, shard)

    def reward_owners(self):
        """每个真实图节点对应一个放置动作。首个固定 LN 的启动开销计给 Q。"""
        owners = {nid: OPERATORS.index(source) for nid, (source, _) in self.rules.items()}
        owners["L0_LN"] = OPERATORS.index("Q")
        for nid in self.compiler.order:
            if nid not in owners:
                # K/V 写入和两个 AllReduce 的所有生产者均属于同一个主算子。
                owner, = {owners[p] for p in self.compiler.dag.predecessors(nid)}
                owners[nid] = owner
        return owners

    def partial(self, choices):
        mapping = dict(self.compiler.fixed_devices)
        mapping["L0_LN"] = self.npu
        for nid, (source, shard) in self.rules.items():
            if nid == "L0_LN":
                continue
            if source in choices:
                mapping[nid] = self.compiler.shard_devices[shard][choices[source]]
        return mapping

    def plan(self, actions):
        if len(actions) != len(OPERATORS) or any(a not in (0, 1) for a in actions):
            raise ValueError("A segment requires nine binary decisions")
        mapping = self.partial(dict(zip(OPERATORS, actions)))
        plan = {"order": self.compiler.order, "device_by_node": mapping}
        if self.compiler.normalize(plan) != plan:
            raise ValueError("Shared placement violates backend constraints")
        return plan


class OperatorTiming:
    """把每次节点提交后整批完成时间上界的增量归入相应主算子。"""

    def __init__(self, owners, start):
        self.owners = owners
        self.horizon = start
        self.seconds = [0.0] * len(OPERATORS)

    def record(self, nid, scheduler):
        new_horizon = max(self.horizon, scheduler._node_finish_time[nid],
                          *scheduler.avail.values(), *scheduler.comm.timeline_end.values())
        self.seconds[self.owners[nid]] += new_horizon - self.horizon
        self.horizon = new_horizon


class PrefixExecution:
    """与 schedule_with_plan 使用同一单节点内核，不在动作之间重置时钟。"""

    def __init__(self, evaluator, snapshot, phase, prompt_length=PROMPT_LENGTH):
        self.evaluator, self.snapshot, self.phase = evaluator, snapshot, phase
        self.graph, self.order = evaluator.compiler.dag, evaluator.compiler.order
        self.cursor = 0
        self.schedule = []
        self.shapes = request_shape(snapshot, phase, prompt_length)
        scheduler = snapshot.scheduler
        scheduler.cost.configure_requests(phase, self.shapes)
        scheduler.batch = len(self.shapes)
        scheduler.seq_len = max(r.query_len + r.kv_len for r in self.shapes)
        scheduler.stats.reset()
        scheduler.stats.set_phase(phase)
        scheduler.peak_runtime_bytes = {}
        scheduler.peak_activation_bytes = {}
        # 仅在一个完整 forward 开始时应用自回归边界；每个 RL step 不加 barrier。
        for device in scheduler.avail:
            scheduler.avail[device] = max(scheduler.avail[device], snapshot.now)
        for link in scheduler.comm.timeline_end:
            scheduler.comm.timeline_end[link] = max(scheduler.comm.timeline_end[link], snapshot.now)
        scheduler.reset_state(clear_caches=False)
        scheduler._get_graph_index(self.graph)

    @property
    def done(self):
        return self.cursor == len(self.order)

    def horizon(self):
        scheduler = self.snapshot.scheduler
        return max(self.snapshot.now, *(t.finish for t in self.schedule),
                   *scheduler.avail.values(), *scheduler.comm.timeline_end.values())

    def advance(self, device_by_node):
        from scheduler import ScheduledTask

        scheduler = self.snapshot.scheduler
        while not self.done:
            nid = self.order[self.cursor]
            node = self.graph.nodes[nid]
            is_comm = scheduler._is_comm_node(node)
            if not is_comm and nid not in device_by_node:
                break
            device = (scheduler.cost.get_host_device() if is_comm else
                      scheduler.cluster.devices[device_by_node[nid]])
            start, finish = scheduler._earliest_finish_on_device(
                self.graph, nid, device, scheduler.label, self.phase, commit=True)
            self.schedule.append(ScheduledTask(nid, "COMM" if is_comm else device.name,
                                               float(start), float(finish)))
            scheduler._after_commit_consume_predecessors(self.graph, nid)
            scheduler._log_scheduled_op_trace(
                nid=nid, op=node.attrs.get("op") or node.name,
                device="COMM" if is_comm else device.name,
                device_type="comm" if is_comm else device.type,
                start=float(start), end=float(finish),
                mode="FIXED_COMM" if is_comm else "FIXED_PLAN")
            self.cursor += 1

        horizon = self.horizon()
        if self.done:
            self.snapshot.now = horizon
            for request in self.shapes:
                self.snapshot.kv_written_tokens[request.request_id] += request.query_len
            scheduler.reset_state(clear_caches=False)
        return horizon


def full_replay(evaluator, segment_actions, prompt_length=PROMPT_LENGTH, batch=1,
                decode_length=DECODE_LENGTH, max_refresh_interval=None):
    """原完整执行路径：作为增量执行的参照，也用于固定基线。"""
    segments = segment_count(decode_length, max_refresh_interval)
    if len(segment_actions) != segments:
        raise ValueError(f"Expected {segments} segment plans")
    snapshot = cold_snapshot(evaluator, prompt_length, batch, decode_length)
    placement = SharedPlacement(evaluator)
    for segment, actions in enumerate(segment_actions):
        phase = "prefill" if segment == 0 else "decode"
        plan = placement.plan(actions)
        for _ in range(segment_tokens(segment, decode_length, max_refresh_interval)):
            evaluator.evaluate(snapshot, plan, phase, request_shape(snapshot, phase, prompt_length), inplace=True)
    return snapshot
