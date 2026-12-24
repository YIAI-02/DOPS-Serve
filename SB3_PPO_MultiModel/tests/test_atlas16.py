"""Qwen3-4B fast 解析模拟，使用四个独立的 ATLAS 设备。"""
import json

import pytest

from dops_sb3.bifocal_pd import pd_trial
from dops_sb3.bifocal_search import export_tp_placement, run_trial, verify_replay
from dops_sb3.execution import ROOT, SharedPlacement, cold_snapshot, full_replay, make_evaluator, request_shape

ENV = "configs/atlas16_tp4.json"


@pytest.fixture(scope="module")
def atlas():
    return make_evaluator(environment=ENV)


def test_shape_and_devices(atlas):
    s = atlas.initial.scheduler
    npu, *pims = atlas.compiler.devices
    assert pims == ["PIM0", "PIM1", "PIM2", "PIM3"]
    assert s.cost.npu_backend == "fast" and s.cost.pim_fast_mode
    assert atlas.shape.head_dim == 128
    nodes = atlas.compiler.dag.nodes
    assert len(nodes) == 36 * 58
    assert sum(n.weight_size or 0 for n in nodes.values()) == 7_266_631_680
    assert nodes["L0_Q_s2"].attrs["q_dim"] == 1024
    assert nodes["L0_K_s2"].attrs["kv_dim"] == 256
    assert nodes["L0_FFN_W1_s3"].attrs["ffn_dim"] == 2432
    for name in atlas.compiler.devices:
        d = s.cluster.devices[name]
        assert d.tflops == (70 if name == npu else 15.36)
        assert s.cost.effective_tflops(1e8, d) == pytest.approx(.9 * d.tflops)
        assert s.buffer.pim_state[name].limit_bytes == (44278 * 2**20 if name == npu else 8 * 2**30)
        if name == npu:
            assert s.cost.mem_time(204_000_000, d) == pytest.approx(0.001 / .9)
        else:
            assert s.cost.pim_mem_time(1_024_000_000, 0, d) == pytest.approx(0.001 / .9)
    assert atlas.compiler.masks[atlas.compiler.node_ids.index("L0_FFN_W1_s3")] == [True] * 5
    assert SharedPlacement(atlas).plan([1] * 9)["device_by_node"]["L0_O_s3"] == "PIM3"
    split = SharedPlacement(atlas).plan([0, 0, 0, 1, 0, 0, 0, 0, 0])["device_by_node"]
    assert split["L0_QK_s3"] == split["L0_Softmax_s3"] == "PIM3"
    assert split["L0_SV_s3"] == npu


def test_block_reservations_use_actual_kv_owners(atlas):
    snapshot = cold_snapshot(atlas, 16, 2, 1)
    s = snapshot.scheduler
    assert s.label.kv_heads_by_pim == {f"PIM{i}": [2 * i, 2 * i + 1] for i in range(4)}
    assert s.label.kv_bytes_by_pim == {f"PIM{i}": 64 * 36 * 1024 for i in range(4)}
    assert s.label.kv_total_bytes == 64 * 144 * 1024
    atlas.release(snapshot, "request_0")
    assert s.label.kv_total_bytes == 32 * 144 * 1024
    s.buffer.pim_state["PIM3"].limit_bytes = s.label.kv_bytes_by_pim["PIM3"]
    assert not atlas.can_reserve(snapshot, 1, 1)
    atlas.release(snapshot, "request_1")
    assert s.label.kv_total_bytes == 0


def test_switch_ports_and_dry_run(atlas):
    s = atlas.initial.clone().scheduler
    reserve = s.comm.reserve
    npu = atlas.compiler.devices[0]
    # 64 kB / 64 GB/s 加上 2 微秒启动延迟。
    for src, dst in [("PIM0", npu), (npu, "PIM0"), ("PIM1", "PIM2")]:
        assert reserve(src, dst, 64_000, 0) == pytest.approx((0, 3e-6))
    assert reserve("PIM3", npu, 64_000, 0, commit=False) == pytest.approx((3e-6, 6e-6))
    assert reserve("PIM3", npu, 64_000, 0) == pytest.approx((3e-6, 6e-6))
    assert reserve("PIM3", "PIM2", 64_000, 0) == pytest.approx((6e-6, 9e-6))
    assert len(s.stats.comm_events) == 5


def test_collective_and_shared_input(atlas):
    snapshot = cold_snapshot(atlas, 8, 1, 1)
    plan = SharedPlacement(atlas).plan([1] * 9)
    step = atlas.evaluate(snapshot, plan, "prefill", request_shape(snapshot, "prefill", 8))
    events = step.comm_events
    ring = [e for e in events if e["tag"] == "allreduce" and e["node_id"] == "L0_AllReduce_O"]
    assert len(ring) == 6 * 4
    assert {e["bytes"] for e in ring} == {8 * 2560 * 2 // 4}
    assert len([e for e in events if e.get("prod_node") == "L0_LN" and e["dst"] == "PIM3"]) == 1


def test_bifocal_plan_replay(tmp_path):
    # 额外的分片与同设备限制只用于可选对照。
    cfg = json.loads((ROOT / ENV).read_text())
    env = tmp_path / "fixed.json"
    env.write_text(json.dumps(dict(cfg, pin_tp_shards=True, qk_sv_same_device=True)))
    fixed = make_evaluator(environment=env)
    assert fixed.compiler.masks[fixed.compiler.node_ids.index("L0_FFN_W1_s3")] == [True, False, False, False, True]
    with pytest.raises(ValueError, match="constraints"):
        SharedPlacement(fixed).plan([0, 0, 0, 1, 0, 0, 0, 0, 0])
    params = json.loads((ROOT / "configs/bifocal_reference.json").read_text())
    result = run_trial(params, 0, save_plans=True, environment=env,
                       prompt_length=8, batch=1, decode_length=2)
    assert result["score_calls"]["lookahead"] > 0
    assert result["phase_stats"][0]["bytes_by_transfer"]["weight_load"] == 7_266_631_680
    for entry in result["plans"]:
        mapping = entry["plan"]["device_by_node"]
        for i in range(36):
            for j in range(4):
                assert mapping[f"L{i}_K_write_s{j}"] == mapping[f"L{i}_V_write_s{j}"] == f"PIM{j}"
                assert mapping[f"L{i}_QK_s{j}"] == mapping[f"L{i}_SV_s{j}"] == mapping[f"L{i}_Softmax_s{j}"]
    assert verify_replay(result) == pytest.approx(result["total_ms"], rel=0, abs=1e-9)
    export_tp_placement(result, tmp_path, project_shared=True)
    assert len((tmp_path / "placement.csv").read_text().splitlines()) == 1 + 2 * 36 * 4
    shared = json.loads((tmp_path / "shared.json").read_text())
    assert sum(shared["phases_ms"]) == pytest.approx(shared["total_ms"])
    assert all(s["action"][3] == s["action"][4] for s in shared["segments"])


def test_pd_uses_cold_shared_baseline(atlas):
    result = pd_trial(ENV, 4, 128, 16)
    pd = full_replay(atlas, [[0] * 9] + [[1] * 9] * 4, 128, 4, 16)
    assert result["total_ms"] == pytest.approx(pd.now * 1000, rel=0, abs=1e-9)
    assert verify_replay(result) == pytest.approx(result["total_ms"], rel=0, abs=1e-9)
    traffic = [p["bytes_by_transfer"].get("weight_load", 0) for p in result["phase_stats"]]
    assert traffic == [7_266_631_680, 7_266_631_680] + [0] * 15


def test_scan_includes_original_defaults():
    params = json.loads((ROOT / "configs/bifocal_atlas_scan.json").read_text())
    assert params["C00"] == json.loads((ROOT / "configs/bifocal_reference.json").read_text())
    assert params["C64"] == {"h": 3, "gamma": 0, "lambda": 0, "plan_hint_max": 3,
                             "eta": 0.1, "amort_alpha": 1}
    assert len({tuple(sorted(p.items())) for p in params.values()}) == len(params) == 80
