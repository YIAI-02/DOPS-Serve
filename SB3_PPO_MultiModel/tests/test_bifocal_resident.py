"""驻留规划不修改真实回放的权重、KV、激活和通信规则。"""
import gzip
import json

import pytest

from dops_sb3.bifocal_pair import shortlist
from dops_sb3.bifocal_resident import ResidentBifocal
from dops_sb3.bifocal_search import bifocal_evaluator
from dops_sb3.bifocal_warm import ENV, PARAMS
from dops_sb3.bifocal_warm_search import measure
from dops_sb3.execution import cold_snapshot, request_shape


@pytest.fixture
def planner():
    ev = bifocal_evaluator(PARAMS, 0, 4, 128, 16, ENV, scheduler_class=ResidentBifocal)
    snap = cold_snapshot(ev, 128, 4, 16)
    s = snap.scheduler
    s.cost.configure_requests("prefill", request_shape(snap, "prefill", 128))
    return s, ev.compiler.dag, s.cluster.devices["PIM0"]


def test_replica_is_charged_after_eviction(planner):
    s, g, pim = planner
    npu = s.cluster.devices["Ascend_310P3_NPU0"]
    node = g.nodes["L0_Q_s0"]
    wid, size = node.weight_id, node.weight_size
    context = dict(label=s.label, batch=4, seq_len=128, phase="prefill")
    for dev in (pim, npu):
        assert s._rank_weight_cached(node, dev)
        assert s._estimate_weight_reload_time(node, dev, **context) == 0
        _, load, prof = s._weight_load_time(node, dev, 0, False, **context)
        assert load == 0 and prof["total_s"] == prof["compute_total_s"] > 0
        assert not s.buffer.is_cached(dev.name, wid)
        s._weight_load_time(node, dev, 0, True, **context)
        assert s.buffer.device_cache[dev.name].used == size
    s.reset_state(clear_caches=False)
    s.buffer.device_cache[pim.name].evict_bytes(size)
    assert s._rank_weight_cached(node, npu) and not s._rank_weight_cached(node, pim)
    assert s._estimate_weight_reload_time(node, pim, **context) > 0
    _, load, prof = s._weight_load_time(node, pim, 0, True, **context)
    assert load > 0 and prof["cache_state"] == "miss"
    assert sum(e["bytes"] for e in s.stats.comm_events if e["tag"] == "weight_load") == size


def test_chain_reserves_each_weight_once_and_counts_kv_and_activations(planner):
    s, g, pim = planner
    first, second = "L0_Q_s0", "L0_O_s0"
    a, b = g.nodes[first], g.nodes[second]
    st = s.buffer.pim_state[pim.name]
    assert st.kv_used_bytes > 0 and s._space(pim.name) == st.limit_bytes - st.kv_used_bytes
    st.act_used_bytes = st.limit_bytes - st.kv_used_bytes - a.weight_size - b.weight_size
    chain = [first, first, second]
    assert s._chain_cached_weights(g, chain, [pim] * 3)[pim.name] == {a.weight_id, b.weight_id}
    st.act_used_bytes += 1
    assert s._chain_cached_weights(g, chain, [pim] * 3)[pim.name] == {a.weight_id}
    assert not s.buffer.device_cache[pim.name].used
    st.act_used_bytes += b.weight_size
    assert not s._can_admit(a, pim)
    assert not s._rank_weight_cached(a, pim)


def test_planning_cache_never_leaks_into_actual_replay(tmp_path):
    params = dict(PARAMS, gamma=0)
    case = (1, 16, 2)
    row = measure(tmp_path, case, "X", params, resident=True)
    path = tmp_path / "X.json.gz"
    with gzip.open(path, "rt") as f:
        saved = json.load(f)
    cold, *warm = saved["rounds"]
    assert saved["charged_B"] == 0
    assert saved["score_calls"]["reuse_nonzero"] == saved["score_calls"]["amort_nonzero"] == 0
    assert not any(cold["resident_before_B"].values())
    assert cold["prefill_weight_B"] == 7_266_631_680
    assert sum(cold["loads_B"]) == sum(saved["admitted_B"].values())
    assert all(sum(r["loads_B"]) == 0 for r in warm)
    entries = {"X": (row, path)}
    pre = shortlist(entries, "prefill", 1)["X"][1]
    dec = shortlist(entries, "decode", 1)["X"][1]
    assert set(pre) == {0} and set(dec) == {1}
    pair = measure(tmp_path, case, "X__X", dict(prefill=params, decode=params), fixed_plans=pre | dec)
    assert pair["warm_mean_ms"] == row["warm_mean_ms"] and pair["cold_ms"] == row["cold_ms"]
