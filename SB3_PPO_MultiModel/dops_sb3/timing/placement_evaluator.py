"""Continuous KV state and fixed-plan execution on the DOPS backend."""
from __future__ import annotations

import copy
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .placement_compiler import StaticPlacementCompiler


@dataclass(frozen=True)
class RequestShape:
    request_id: str
    query_len: int
    kv_len: int


@dataclass
class PlacementSnapshot:
    scheduler: Any
    now: float = 0.0
    kv_reserved_tokens: dict[str, int] = field(default_factory=dict)
    kv_written_tokens: dict[str, int] = field(default_factory=dict)

    def clone(self):
        # The diagnostic log handle is not simulated state and cannot be copied.
        return copy.deepcopy(self, {id(self.scheduler.cost.logger): self.scheduler.cost.logger})


@dataclass
class StepResult:
    duration_s: float
    snapshot: PlacementSnapshot
    schedule: list[Any]
    comm_events: list[dict[str, Any]]
    host_evaluator_s: float
    peak_runtime_bytes: dict[str, int]


class PlacementEvaluator:
    def can_reserve(self, snapshot, prompt_len, max_tokens):
        tokens = self._allocated_tokens(snapshot, prompt_len + max_tokens)
        states = snapshot.scheduler.buffer.pim_state
        return all(tokens * size <= states[p].limit_bytes - self.kv_headroom_bytes
                   for p, size in self.kv_bytes_per_token.items())

    def _allocated_tokens(self, snapshot, extra=0):
        # Round each request independently. The logical write limit stays exact.
        block = self.config.get("kv_block_tokens", 1)
        return sum((n + block - 1) // block * block
                   for n in (*snapshot.kv_reserved_tokens.values(), extra))

    def reserve(self, snapshot, request_id, prompt_len, max_tokens):
        if request_id in snapshot.kv_reserved_tokens:
            raise ValueError(f"duplicate KV reservation: {request_id}")
        if not self.can_reserve(snapshot, prompt_len, max_tokens):
            raise ValueError(f"KV capacity exceeded for {request_id}")
        snapshot.kv_reserved_tokens[request_id] = prompt_len + max_tokens
        snapshot.kv_written_tokens[request_id] = 0
        self._update_budgets(snapshot)

    def release(self, snapshot, request_id):
        del snapshot.kv_reserved_tokens[request_id]
        del snapshot.kv_written_tokens[request_id]
        self._update_budgets(snapshot)

    def _update_budgets(self, snapshot):
        scheduler = snapshot.scheduler
        tokens = self._allocated_tokens(snapshot)
        label = scheduler.label
        label.kv_bytes_by_pim = {p: tokens * size for p, size in self.kv_bytes_per_token.items()}
        label.kv_total_bytes = label.kv_total_bytes_all = label.kv_total_bytes_on_pim = sum(label.kv_bytes_by_pim.values())
        for device, reserved in label.kv_bytes_by_pim.items():
            state = scheduler.buffer.pim_state[device]
            scheduler.buffer.register_pim_device(
                device, phy_bytes=state.phy_bytes, runtime_limit_bytes=state.limit_bytes,
                kv_reserved_bytes=reserved, kv_in_pim=True,
                weight_cache_capacity_bytes=state.limit_bytes - reserved,
            )

    def evaluate(self, snapshot, fixed_plan, phase, request_shapes, *, inplace=False):
        begin = time.perf_counter()
        if phase not in {"prefill", "decode"} or not request_shapes:
            raise ValueError("evaluate requires a phase and non-empty request shapes")
        if tuple(fixed_plan["order"]) != self.compiler.order:
            raise ValueError("placement v1 requires the compiler's fixed topological order")
        canonical = self.compiler.normalize(fixed_plan)
        if canonical["device_by_node"] != fixed_plan["device_by_node"]:
            raise ValueError("fixed plan differs from the canonical PIM ownership")
        shapes = tuple(request_shapes)
        if len({r.request_id for r in shapes}) != len(shapes):
            raise ValueError("duplicate request IDs in one execution step")
        for r in shapes:
            if r.query_len <= 0 or r.kv_len != snapshot.kv_written_tokens[r.request_id]:
                raise ValueError(f"{r.request_id}: request shape disagrees with actual KV ledger")
            if (phase == "prefill" and r.kv_len != 0) or (phase == "decode" and r.query_len != 1):
                raise ValueError("v1 uses complete prefill and single-token decode")
            if r.kv_len + r.query_len > snapshot.kv_reserved_tokens[r.request_id]:
                raise ValueError(f"{r.request_id}: KV write exceeds declared reservation")
        successor = snapshot if inplace else snapshot.clone()
        start_time = snapshot.now
        scheduler = successor.scheduler
        scheduler.cost.configure_requests(phase, shapes)
        scheduler.batch = len(shapes)
        scheduler.seq_len = max(r.query_len + r.kv_len for r in shapes)
        scheduler.stats.reset()
        scheduler.peak_runtime_bytes = {}
        scheduler.peak_activation_bytes = {}
        for device in scheduler.avail:
            scheduler.avail[device] = max(scheduler.avail[device], snapshot.now)
        for link in scheduler.comm.timeline_end:
            scheduler.comm.timeline_end[link] = max(scheduler.comm.timeline_end[link], snapshot.now)
        schedule = scheduler.schedule_with_plan(self.compiler.dag, phase, fixed_plan)
        if tuple(t.node_id for t in schedule) != tuple(fixed_plan["order"]):
            raise ValueError("backend changed the fixed order")
        if {t.node_id: t.device for t in schedule if t.device != "COMM"} != fixed_plan["device_by_node"]:
            raise ValueError("backend changed the fixed placement")
        if any(not math.isfinite(t.finish) or t.start < snapshot.now for t in schedule):
            raise ValueError("non-finite execution or violated replay time lower bound")
        successor.now = max(snapshot.now, scheduler.makespan(schedule), *scheduler.avail.values(), *scheduler.comm.timeline_end.values())
        for request in shapes:
            successor.kv_written_tokens[request.request_id] += request.query_len
        result = StepResult(
            successor.now - start_time, successor, schedule,
            list(scheduler.stats.comm_events), time.perf_counter() - begin,
            dict(scheduler.peak_runtime_bytes),
        )
        # A phase executes the whole DAG. Its temporary activations have no
        # consumers in the next phase; weight/KV/link/device state remains live.
        scheduler.reset_state(clear_caches=False)
        return result


class FixedPlacementEvaluator(PlacementEvaluator):
    """Environment cost and execution only; no learned policy is loaded."""

    def __init__(self, backend_root, config_path, parameters, kv_headroom_bytes, *, model_variant=None, workload=None):
        sys.path.insert(0, str(Path(backend_root) / "src"))
        import config as native_config
        for name, value in parameters.items():
            setattr(native_config, name, value)
        from mainlib.cli import _apply_runtime_config_overrides, _load_cfg_from_json
        from mainlib.kv_policy import _apply_kv_place_constraints, _make_label_given_kv_place
        from mainlib.shared import GlobalMemoryManager, build_graph, demo_cluster
        from .placement_cost import RaggedCostModel, ContinuousScheduler

        cfg = _load_cfg_from_json(str(config_path))
        if workload is not None:
            cfg.update(workload)
        if model_variant is not None:
            cfg["model_variant"] = model_variant
        _apply_runtime_config_overrides(cfg)
        cluster = demo_cluster(cfg)
        graph, self.shape = build_graph(cfg)
        label, feasible = _make_label_given_kv_place(cfg=cfg, cluster=cluster, graph=graph,
                                                   shape=self.shape, kv_place="pim")
        if not feasible:
            raise ValueError("Configuration cannot place KV on PIM")
        graph = _apply_kv_place_constraints(graph, "pim")
        label.kv_total_bytes = label.kv_total_bytes_all = label.kv_total_bytes_on_pim = 0
        label.kv_bytes_by_pim = dict.fromkeys(label.kv_heads_by_pim, 0)
        if cfg.get("pin_tp_shards"):
            label.tp_pims = tuple(label.kv_heads_by_pim)
            if len(label.tp_pims) != cfg["tp_qkv_effective"] or len(label.tp_pims) != cfg["tp_ffn_effective"]:
                raise ValueError("Pinned TP requires one attention and FFN shard per PIM")
        label.qk_sv_same_device = cfg.get("qk_sv_same_device", False)
        cost = RaggedCostModel(cluster, dtype=cfg["dtype"], npu_backend=cfg["npu_backend"],
                               pim_fast_mode=cfg["pim_fast_mode"], tp_qkv=cfg["tp_qkv"],
                               tp_ffn=cfg["tp_ffn"], simulation_log_file="/dev/null")
        scheduler = ContinuousScheduler(cluster, cost, label, batch=1, seq_len=cfg["prefill_len"],
                                        buffer=GlobalMemoryManager())
        scheduler.reset_state()
        scheduler.set_storage_format_map({n.weight_id: cfg["weight_format"]
                                          for n in graph.nodes.values() if n.weight_id})
        self.compiler = StaticPlacementCompiler(graph, scheduler)
        self.initial = PlacementSnapshot(scheduler)
        per_head = 2 * self.shape.head_dim * self.shape.layer_num * label.kv_dtype_bytes
        self.kv_bytes_per_token = {p: int(per_head * len(heads)) for p, heads in label.kv_heads_by_pim.items()}
        self.kv_headroom_bytes = int(kv_headroom_bytes)
        self.config = cfg

