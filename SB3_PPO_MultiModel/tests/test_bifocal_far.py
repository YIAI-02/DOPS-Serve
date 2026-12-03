"""验证 far 评分的运行状态隔离、未来长度边界和原 near/一致性机制。"""
import copy
import random

import pytest

from dops_sb3.bifocal_search import (
    BifocalScheduler, ContinuousBifocal, FarFocusBifocal, run_trial,
    scheduler_bifocal, scheduler_common, config,
)
from dops_sb3.execution import REFRESH_TOKENS, cold_snapshot, make_evaluator, request_shape
from dops_sb3.timing.placement_evaluator import RequestShape
from task_graph import TaskGraph


@pytest.fixture
def context(monkeypatch):
    for module in (config, scheduler_common, scheduler_bifocal):
        monkeypatch.setattr(module, "SCHED_WEIGHT_BIAS_ETA", 0.0)
        monkeypatch.setattr(module, "SCHED_JOINT_LK_CONSIST_LAMBDA", 0.25)
    evaluator = make_evaluator()
    base = evaluator.initial.scheduler
    scheduler = FarFocusBifocal(base.cluster, base.cost, base.label, batch=1, seq_len=64,
                               buffer=base.buffer, rand_seed=0)
    scheduler.reset_state()
    scheduler.set_storage_format_map(dict(base.storage_fmt_map))
    evaluator.initial.scheduler = scheduler
    snapshot = cold_snapshot(evaluator)
    scheduler = snapshot.scheduler
    scheduler.peak_activation_bytes = {}
    scheduler.peak_runtime_bytes = {}
    scheduler.cost.configure_requests("prefill", request_shape(snapshot, "prefill"))
    graph = TaskGraph()
    original = evaluator.compiler.dag
    for nid, node in original.nodes.items():
        if nid.startswith("L0_"):
            graph.add_node(node)
    for nid in graph.nodes:
        for child in original.successors(nid):
            if child in graph.nodes:
                graph.add_edge(nid, child)
    return graph, scheduler


def execution_state(scheduler):
    return copy.deepcopy((scheduler.buffer, scheduler.avail, scheduler.comm.timeline_end,
                          scheduler._plan_hint, scheduler._weight_plan_hint,
                          scheduler._rng.getstate(), random.getstate(),
                          scheduler._node_finish_time, scheduler._node_placement,
                          scheduler._act_resident, scheduler._act_refcnt,
                          scheduler.cost.request_shapes, scheduler.cost._flops_cache,
                          scheduler.cost._activation_bytes_cache))


def test_near_and_greedy_selection_are_inherited():
    assert FarFocusBifocal.schedule is BifocalScheduler.schedule
    for name in ("_earliest_finish_on_device", "_lookahead_window_estimate",
                 "_simulate_chain_finish", "_build_lookahead_chain",
                 "_update_plan_hints", "_update_weight_hint_after_commit"):
        assert getattr(FarFocusBifocal, name) is getattr(ContinuousBifocal, name)


def test_future_profile_does_not_change_execution_state(context):
    graph, scheduler = context
    original_cost = scheduler.cost
    shapes = original_cost.request_shapes
    flops_cache = original_cost._flops_cache
    before = execution_state(scheduler)
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    assert scheduler.cost is original_cost
    assert scheduler.cost.request_shapes is shapes
    assert scheduler.cost._flops_cache is flops_cache
    assert scheduler.seq_len == 64
    assert execution_state(scheduler) == before


def test_delta_is_same_shape_same_format_profile_difference(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    shadow = scheduler._isolated_copy()
    shadow._advance_shadow_phase(shadow._next_decode_shapes(scheduler.cost.request_shapes))
    for name, cost in scheduler.future_costs["L0_K_s0"].items():
        dev, node = shadow.cluster.devices[name], graph.nodes["L0_K_s0"]
        fmt = shadow._weight_storage_format_for_wid(node.weight_id)
        args = dict(src_storage_fmt=fmt, cached_fmt=shadow._weight_resident_format(dev, fmt),
                    label=shadow.label, batch=shadow.batch, seq_len=shadow.seq_len, phase="decode")
        miss = shadow._weight_service_profile_no_contention(node, dev, cached=False, **args)
        hit = shadow._weight_service_profile_no_contention(node, dev, cached=True, **args)
        assert cost["delta_s"] == miss["total_s"] - hit["total_s"]
        assert cost["hit_s"] == hit["total_s"] > 0


def test_k_future_communication_uses_one_token_output(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    npu = scheduler.cluster.devices["Ascend_910B_NPU0"]
    pim = scheduler.cluster.devices["PIM0"]
    # Qwen 的单 shard K 输出是 1 个 KV head × 128 × FP16 = 256 bytes。
    expected = scheduler._estimate_transfer_time(
        npu, pim, 256, src_fmt=scheduler.cost.device_preferred_fmt(npu))
    costs = scheduler.future_costs["L0_K_s0"]
    assert costs[npu.name]["required_output_s"] == pytest.approx(expected, abs=1e-15)
    assert costs[pim.name]["required_output_s"] == 0
    assert costs[npu.name]["hit_s"] < 1e-6


@pytest.mark.parametrize("stride", [1, 16, 256])
def test_public_horizon_is_independent_of_refresh_stride(context, stride):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "decode", mode="both", stride=stride,
                                reserved_decode_tokens=512, cur_token_idx=31)
    assert scheduler.far_repeats == 480
    npu = scheduler.cluster.devices["Ascend_910B_NPU0"]
    assert scheduler._future_bias("L0_K_s0", npu, "decode") > 0


@pytest.mark.parametrize("token", [511, 512])
def test_no_stride_floor_at_budget_end(context, token):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "decode", mode="both", stride=256,
                                reserved_decode_tokens=512, cur_token_idx=token)
    assert scheduler.far_repeats == 0
    assert scheduler.future_costs == {}
    assert scheduler._decode_phase_amortization_bias(graph, "L0_K_s0", scheduler.cluster.devices["PIM0"], "decode") == 0


@pytest.mark.parametrize("batch", [1, 16])
def test_one_profile_table_covers_budget_and_kv_lengths(context, monkeypatch, batch):
    graph, scheduler = context
    scheduler.batch = batch
    scheduler.prepare_far_focus(graph, "decode", mode="both")
    plan = scheduler.decode_far_plan
    profile = scheduler._weight_service_profile_no_contention
    calls = []

    def record(*args, **kwargs):
        calls.append(1)
        return profile(*args, **kwargs)

    monkeypatch.setattr(scheduler, "_weight_service_profile_no_contention", record)
    tables, counts = [], []
    for budget, kv_len in ((2, 64), (4096, 1024), (4096, 8192)):
        scheduler.cost.configure_requests("decode", tuple(RequestShape(str(i), 1, kv_len) for i in range(batch)))
        calls.clear()
        scheduler.prepare_far_focus(graph, "decode", mode="both", previous_decode_plan=plan,
                                    reserved_decode_tokens=budget)
        tables.append(scheduler.future_costs)
        counts.append(len(calls))
    assert tables[0] == tables[1] == tables[2]
    assert counts == [2 * sum(map(len, tables[0].values()))] * 3


def test_prefill_prices_predicted_device_not_candidate(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    nid = "L0_K_s0"
    target = scheduler.prefill_targets[graph.nodes[nid].weight_id]
    other = next(scheduler.cluster.devices[name] for name in scheduler.future_costs[nid] if name != target)
    cost = scheduler.future_costs[nid][target]
    assert scheduler._future_bias(nid, other, "prefill") == pytest.approx(cost["miss_s"] + cost["required_output_s"])
    matched = scheduler._future_bias(nid, scheduler.cluster.devices[target], "prefill")
    assert matched == pytest.approx(cost["hit_s"] + cost["required_output_s"])
    assert matched < scheduler._future_bias(nid, other, "prefill")


def test_prefill_unavailable_prediction_is_exact_zero(context, monkeypatch):
    graph, scheduler = context
    monkeypatch.setattr(scheduler, "_predict_decode_plan", lambda g, phase: (None, None))
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    assert scheduler.far_repeats == 0
    assert scheduler._future_bias("L0_K_s0", scheduler.cluster.devices["PIM0"], "prefill") == 0.0


def test_unstable_prediction_disables_prefill_far(context, monkeypatch):
    graph, scheduler = context
    original = FarFocusBifocal._first_weight_devices
    calls = 0
    def changing(self, g, plan):
        nonlocal calls
        calls += 1
        result = original(self, g, plan)
        if calls == 2:
            result[next(iter(result))] = "changed"
        return result
    monkeypatch.setattr(FarFocusBifocal, "_first_weight_devices", changing)
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    assert scheduler.far_repeats == 0
    assert scheduler.future_costs == {}


def test_working_set_is_unique_per_device_and_candidate_sensitive(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "decode", mode="both")
    nid, other_nid = "L0_K_s0", "L0_Q_s0"
    npu = scheduler.cluster.devices["Ascend_910B_NPU0"]
    pim = scheduler.cluster.devices["PIM0"]
    assignments = scheduler.decode_far_plan["device_by_node"]
    for n in (nid, other_nid):
        assignments[n] = pim.name
    work = scheduler._working_sets(graph, assignments)
    scheduler.buffer.device_cache[pim.name].capacity = work[pim.name]
    cost = scheduler.future_costs[nid][pim.name]
    baseline = scheduler._future_bias(nid, pim, "decode")
    scheduler._node_placement[other_nid] = npu.name
    scheduler.buffer.device_cache[pim.name].capacity = work[pim.name] - 1
    # 本轮已提交的工作集变小，不能沿用上一份计划的 W_k。
    assert scheduler._future_bias(nid, pim, "decode") == baseline
    scheduler._node_placement.clear()
    assert scheduler._future_bias(nid, pim, "decode") == pytest.approx(baseline + scheduler.far_repeats * cost["delta_s"])
    scheduler._model_total_weight_bytes = 10**30
    assert scheduler._device_can_hold_all_weights(pim, scheduler.buffer.device_cache[pim.name].capacity)
    assert not scheduler._device_can_hold_all_weights(pim, scheduler.buffer.device_cache[pim.name].capacity + 1)
    duplicate = copy.copy(graph.nodes[nid]); duplicate.id = "duplicate"
    graph.add_node(duplicate)
    assignments[duplicate.id] = pim.name
    assert scheduler._working_sets(graph, assignments)[pim.name] == work[pim.name]


def test_shadow_replay_isolated_and_activation_eviction_is_a_miss(context):
    graph, scheduler = context
    one = TaskGraph(); one.add_node(graph.nodes["L0_K_s0"])
    nid = "L0_K_s0"; node = one.nodes[nid]
    pim = scheduler.cluster.devices["PIM0"]
    scheduler.cost.configure_requests("decode", (RequestShape("single_request", 1, 64),))
    scheduler.seq_len = 65
    plan = {"order": (nid,), "device_by_node": {nid: pim.name}}
    scheduler.buffer.device_cache[pim.name].capacity = node.weight_size
    state = scheduler.buffer.pim_state[pim.name]
    state.limit_bytes = state.kv_used_bytes + node.weight_size
    assert scheduler.buffer.mark_cached(pim.name, node.weight_id, node.weight_size, fmt="PIM-OPT")
    scheduler._plan_hint[nid] = pim.name
    scheduler._weight_plan_hint[node.weight_id] = "pim"
    scheduler.prepare_far_focus(one, "decode", mode="both", previous_decode_plan=plan, shadow_replay=True,
                                reserved_decode_tokens=REFRESH_TOKENS)
    before = execution_state(scheduler)
    assert scheduler._shadow_hits(one, nid, pim, "decode") == [False] * (REFRESH_TOKENS - 1)
    cost = scheduler.future_costs[nid][pim.name]
    assert scheduler._future_bias(nid, pim, "decode") == pytest.approx((REFRESH_TOKENS - 1) * cost["miss_s"])
    assert execution_state(scheduler) == before
    # 激活有足够空间时，相同当前快照上的全部后续访问应命中。
    state.limit_bytes += 4096
    assert scheduler._shadow_hits(one, nid, pim, "decode") == [True] * (REFRESH_TOKENS - 1)


def test_device_consistency_penalty_is_retained(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    idx = scheduler._get_graph_index(graph)
    node = graph.nodes["L0_K_s0"]
    npu = scheduler.cluster.devices["Ascend_910B_NPU0"]
    without = scheduler._weight_reuse_bias(graph, idx, node.id, npu, "prefill")
    scheduler._weight_plan_hint[node.weight_id] = "pim"
    with_hint = scheduler._weight_reuse_bias(graph, idx, node.id, npu, "prefill")
    expected = 0.25 * scheduler._estimate_weight_reload_time(
        node, npu, label=scheduler.label, batch=1, seq_len=64, phase="prefill")
    assert with_hint - without == pytest.approx(expected, abs=1e-15)
    scheduler.kappa = 0
    assert scheduler._weight_reuse_bias(graph, idx, node.id, npu, "prefill") == pytest.approx(expected)


def test_hidden_stop_does_not_change_decisions(context):
    graph, scheduler = context
    plans = []
    for stop in (1, 10000):
        shadow = scheduler._isolated_copy()
        shadow.set_decode_context(cur_token_idx=0, total_decode_tokens=stop)
        shadow.prepare_far_focus(graph, "decode", mode="both")
        plans.append(shadow.export_fixed_plan(shadow.schedule(graph, "decode")))
    assert plans[0] == plans[1]


def test_decode_only_disables_prefill(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="decode-only")
    assert scheduler.far_repeats == 0
    assert scheduler._future_bias("L0_K_s0", scheduler.cluster.devices["PIM0"], "prefill") == 0


def test_runner_stride_and_prefix_do_not_depend_on_hidden_eos():
    params = {"h": 2, "gamma": 0.5, "lambda": 0.25, "plan_hint_max": 3,
              "eta": 0, "far_mode": "both"}
    short = run_trial(params, 0, save_plans=True, save_profiles=False,
                      decode_length=1, reserved_decode_tokens=32, max_refresh_interval=256)
    long = run_trial(params, 0, save_plans=True, save_profiles=False,
                     decode_length=2, reserved_decode_tokens=32, max_refresh_interval=256)
    assert short["refresh_interval"] == long["refresh_interval"] == REFRESH_TOKENS
    assert short["plans"] == long["plans"]
    assert short["phases_ms"] == long["phases_ms"][:2]


def test_runner_cap_checks_instead_of_clipping_external_stride():
    with pytest.raises(ValueError, match="exceeds max_refresh_interval"):
        run_trial({}, 0, refresh_interval=8, max_refresh_interval=4)


def test_runner_prices_public_budget_beyond_next_refresh(monkeypatch):
    observed = []
    prepare = FarFocusBifocal.prepare_far_focus

    def record(self, graph, phase, **kwargs):
        prepare(self, graph, phase, **kwargs)
        observed.append((phase, self.far_repeats))

    monkeypatch.setattr(FarFocusBifocal, "prepare_far_focus", record)
    params = {"h": 2, "gamma": 0.5, "lambda": 0.25, "plan_hint_max": 3,
              "eta": 0, "far_mode": "both"}
    run_trial(params, 0, decode_length=2, reserved_decode_tokens=512,
              refresh_interval=1, save_profiles=False)
    assert observed == [("prefill", 1), ("decode", 511), ("decode", 510)]


def test_decode_far_has_zero_minimum_per_node(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "decode", mode="both")
    for nid in ("L0_K_s0", "L0_FFN_W1_s0"):
        values = [scheduler._decode_phase_amortization_bias(
            graph, nid, scheduler.cluster.devices[name], "decode")
            for name in scheduler.future_costs[nid]]
        assert min(values) == 0


def test_centering_preserves_differences_and_excludes_infeasible_devices(context, monkeypatch):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "decode", mode="both")
    nid = "L0_K_s0"
    devices = [scheduler.cluster.devices[name] for name in scheduler.future_costs[nid]]
    raw = [scheduler._future_bias(nid, d, "decode") for d in devices]
    centered = [scheduler._decode_phase_amortization_bias(graph, nid, d, "decode") for d in devices]
    assert centered == pytest.approx([value - min(raw) for value in raw])
    cheapest = devices[raw.index(min(raw))]
    eft = scheduler._earliest_finish_on_device

    def feasible(g, n, dev, *args, **kwargs):
        return (0, float("inf")) if dev.name == cheapest.name else eft(g, n, dev, *args, **kwargs)

    monkeypatch.setattr(scheduler, "_earliest_finish_on_device", feasible)
    others = [scheduler._decode_phase_amortization_bias(graph, nid, d, "decode")
              for d in devices if d.name != cheapest.name]
    assert min(others) == 0


def test_zero_capacity_is_not_replaced_by_physical_memory(context):
    _, scheduler = context
    pim = scheduler.cluster.devices["PIM0"]
    scheduler.buffer.device_cache[pim.name].capacity = 0
    assert not scheduler._device_can_hold_all_weights(pim, 1)
    assert scheduler._device_can_hold_all_weights(pim, 0)


@pytest.mark.parametrize("old_mode, expected", [("legacy", "decode-only"), ("prefill", "both")])
def test_old_modes_and_windows_are_explicitly_migrated(old_mode, expected):
    params = {"h": 2, "gamma": 0.5, "lambda": 0.25, "plan_hint_max": 3,
              "eta": 0, "far_mode": old_mode, "reuse_window": 128, "prefill_reuse_window": 64,
              "kappa": 0}
    with pytest.warns(FutureWarning, match="参数已迁移"):
        result = run_trial(params, 0, decode_length=0, save_profiles=False)
    assert result["far_mode"] == expected


def test_shadow_replays_all_remaining_weight_accesses(context):
    graph, scheduler = context
    two = TaskGraph()
    node = graph.nodes["L0_K_s0"]
    two.add_node(node)
    other = copy.copy(node)
    other.id, other.weight_id = "other", "other_weight"
    two.add_node(other)
    pim = scheduler.cluster.devices["PIM0"]
    scheduler.cost.configure_requests("decode", (RequestShape("single_request", 1, 64),))
    scheduler.seq_len = 65
    plan = {"order": (node.id, other.id), "device_by_node": {node.id: pim.name, other.id: pim.name}}
    scheduler.buffer.device_cache[pim.name].capacity = node.weight_size
    assert scheduler.buffer.mark_cached(pim.name, node.weight_id, node.weight_size, fmt="PIM-OPT")
    scheduler.prepare_far_focus(two, "decode", mode="both", previous_decode_plan=plan, shadow_replay=True,
                                reserved_decode_tokens=REFRESH_TOKENS)
    before = execution_state(scheduler)
    assert scheduler._shadow_hits(two, node.id, pim, "decode") == [False] * (REFRESH_TOKENS - 1)
    assert execution_state(scheduler) == before


def test_shadow_prefill_also_prices_k_star(context):
    graph, scheduler = context
    one = TaskGraph(); one.add_node(graph.nodes["L0_K_s0"])
    nid = "L0_K_s0"
    scheduler.prepare_far_focus(one, "prefill", mode="both", shadow_replay=True)
    target = scheduler.prefill_targets[one.nodes[nid].weight_id]
    other = next(scheduler.cluster.devices[name] for name in scheduler.future_costs[nid] if name != target)
    before = execution_state(scheduler)
    cost = scheduler.future_costs[nid][target]
    assert scheduler._future_bias(nid, other, "prefill") == pytest.approx(cost["miss_s"] + cost["required_output_s"])
    assert execution_state(scheduler) == before


def test_prefill_working_set_and_target_share_the_forecast_plan(context):
    graph, scheduler = context
    scheduler.prepare_far_focus(graph, "prefill", mode="both")
    nid = "L0_K_s0"
    target = scheduler.prefill_targets[graph.nodes[nid].weight_id]
    dev = scheduler.cluster.devices[target]
    work = scheduler._working_sets(graph, scheduler.decode_far_plan["device_by_node"])
    scheduler.buffer.device_cache[target].capacity = work[target] - 1
    other = next(n for n in scheduler.decode_far_plan["order"]
                 if n != nid and graph.nodes[n].weight_id and scheduler.decode_far_plan["device_by_node"][n] == target)
    scheduler._node_placement[other] = next(name for name in scheduler.cluster.devices if name != target)
    cost = scheduler.future_costs[nid][target]
    assert scheduler._future_bias(nid, dev, "prefill") == pytest.approx(cost["miss_s"] + cost["required_output_s"])
