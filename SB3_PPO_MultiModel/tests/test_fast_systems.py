"""Fast 论文配置、算子计时、TP4 状态及跨方法回放。"""
import json

import numpy as np
import pytest

from dops_sb3.bifocal_warm import batches
from dops_sb3.bifocal_warm_search import ppo_plans
from dops_sb3.env import PlacementEnv
from dops_sb3.execution import (
    HARDWARE, QWEN3, ROOT, SharedPlacement, environment_path, full_replay, make_evaluator,
    model_shapes, workload_key,
)
from dops_sb3.timing.placement_evaluator import RequestShape


@pytest.fixture(scope="module", params=HARDWARE)
def system(request):
    return request.param, make_evaluator(environment=HARDWARE[request.param])


def test_rank_resources_and_switch(system):
    name, ev = system
    scheduler = ev.initial.clone().scheduler
    cluster, cost = scheduler.cluster, scheduler.cost
    npu, *pims = (cluster.devices[n] for n in ev.compiler.devices)
    assert len(pims) == 4 and ev.config["tp_qkv_effective"] == ev.config["tp_ffn_effective"] == 4
    assert cost.npu_backend == "fast" and cost.pim_fast_mode
    if name == "system1":
        assert (cost.dtype, npu.tflops) == ("fp16", 70)
        assert sum(p.tflops for p in pims) == pytest.approx(2.4576)
        assert all(p.freq_ghz == .3 for p in pims)
        npu_bw, pim_bw, capacity, link = 204, 153.6, 1_800_000_000, 16
    else:
        assert (cost.dtype, npu.tflops, npu.mem_capacity_GB) == ("bf16", 61.60384, 16)
        assert sum(p.tflops for p in pims) == pytest.approx(14.4769024)
        assert all(p.freq_ghz == .8836 and p.arch == "ATLAS_8ch" for p in pims)
        npu_bw, pim_bw, capacity, link = 481.28, 512, 8 * 2**30, 64
    assert cost.mem_time(npu_bw * 1e9, npu) == pytest.approx(1 / .9)
    for p in pims:
        assert cost.pim_mem_time(int(pim_bw * 1e9), 0, p) == pytest.approx(1 / .9)
        assert scheduler.buffer.pim_state[p.name].limit_bytes == capacity
    assert scheduler.comm.reserve("CPU0", "PIM0", link * 1000, 0) == pytest.approx((0, 3e-6))
    start, _ = scheduler.comm.reserve(npu.name, "PIM1", link * 1000, 0)
    assert start == pytest.approx(3e-6 if name == "system1" else 0)
    assert scheduler.comm.reserve("PIM0", "CPU0", link * 1000, 0)[0] == 0


@pytest.mark.parametrize("variant,layers,hidden,ffn,heads", [
    ("qwen3-4b", 36, 2560, 9728, 32),
    ("qwen3-8b", 36, 4096, 12288, 32),
    ("qwen3-14b", 40, 5120, 17408, 40),
])
def test_qwen3_graph_and_storage(variant, layers, hidden, ffn, heads):
    ev = make_evaluator(variant, environment=HARDWARE["system2"])
    s = ev.shape
    assert (s.layer_num, s.dim, s.ffn_dim, s.n_heads, s.n_kv_heads, s.head_dim) == (layers, hidden, ffn, heads, 8, 128)
    assert set(ev.kv_bytes_per_token.values()) == {layers * 1024}
    graph = ev.compiler.dag
    matrix = 2 * hidden * (2 * (heads + 8) * 128 + 3 * ffn)
    norms = 4 * (2 * hidden + 2 * 128 * 4)
    expected = layers * (matrix + norms) + 4 * hidden + 2 * 151936 * hidden
    assert sum(n.weight_size for n in graph.nodes.values()) == expected
    assert graph.nodes["FinalNorm"].weight_size == hidden * 4
    assert graph.nodes["LM_HEAD_s3"].weight_size == 2 * 151936 * hidden // 4
    plan = SharedPlacement(ev).plan([0, 0, 0, 1, 0, 0, 0, 0, 1])["device_by_node"]
    assert plan["L0_QK_s3"] == plan["L0_Softmax_s3"] == plan["LM_HEAD_s3"] == "PIM3"
    assert plan["L0_SV_s3"] == ev.compiler.devices[0]
    cost = ev.initial.clone().scheduler.cost
    cost.configure_requests("prefill", [RequestShape(str(i), 128, 0) for i in range(4)])
    assert cost.estimate_flops(graph.nodes["LM_HEAD_s3"], 4, 128, "prefill") == 2 * hidden * 151936


@pytest.mark.parametrize("phase,q,past", [("prefill", 128, 0), ("decode", 1, 128)])
def test_roofline_utilization_and_launch(system, phase, q, past):
    _, ev = system
    sched = ev.initial.clone().scheduler
    cost = sched.cost
    cost.configure_requests(phase, [RequestShape(str(i), q, past) for i in range(4)])
    node = ev.compiler.dag.nodes["L1_FFN_W1_s2"]
    flops = 2 * 4 * q * 2560 * 2432
    data = node.weight_size + 2 * 4 * q * (2560 + 2432)
    for devname in ev.compiler.devices:
        dev = sched.cluster.devices[devname]
        launch = 5e-6 if dev.type == "npu" else 10e-6
        stage = cost.weighted_compute_stage(node, dev, sched.label, 4, q + past, phase, resident_weight_fmt="ND")
        assert stage.b1_s == pytest.approx(data / (dev.mem_bw_GBs * 2**30 * .9))
        assert stage.b2_s == pytest.approx(flops / (dev.tflops * 1e12 * .9))
        assert stage.launch_overhead_s == pytest.approx(launch)
        assert stage.total_s == pytest.approx(max(stage.b1_s, stage.b2_s) + launch)
        for nid in ("L1_LN", "L1_Softmax_s0", "L1_SwiGLU_s0", "L1_Add1", "L1_QK_s0", "L1_FFN_W1_s2", "LM_HEAD_s0"):
            op = ev.compiler.dag.nodes[nid]
            f = cost.estimate_flops(op, 4, q + past, phase)
            rd, wr = cost.estimate_activation_bytes(op, 4, q + past, phase)
            t_compute = f / (dev.tflops * 1e12 * .9)
            t_memory = (rd + wr + op.weight_size) / (dev.mem_bw_GBs * 2**30 * .9)
            actual = cost.node_device_cost(op, dev, sched.label, 4, q + past, phase)
            assert actual == pytest.approx(max(t_compute, t_memory) + launch)


@pytest.mark.parametrize("variant,width", [("A", 21), ("B", 27), ("C", 12), ("D", 19), ("C8", 11), ("C22", 25)])
def test_tp4_observation_and_reward(variant, width):
    workload = dict(model_variant=QWEN3[0], batch=1, prefill_len=8, decode_len=1)
    ev = make_evaluator(environment=HARDWARE["system2"])
    env = PlacementEnv(variant=variant, workloads=[workload], evaluators={QWEN3[0]: ev}, model_heads=True,
                       normalizations={workload_key(workload): 1.0})
    obs, _ = env.reset()
    assert obs.shape == (width,)
    rewards = 0
    for _ in range(env.episode_steps):
        action = int(env.phase == "decode")
        obs, reward, done, _, info = env.step(np.full(9, action) if env.segment_actions else action)
        rewards += reward
        assert env.observation_space.contains(obs)
    assert done and -rewards == pytest.approx(info["latency_s"])
    assert info["latency_s"] == pytest.approx(full_replay(ev, [[0]*9, [1]*9], 8, 1, 1).now)


def test_ppo_and_pd_replay_same_schedule(system):
    name, _ = system
    case = (1, 8, 1, 1)
    pd = list(batches("PD", *case, environment=HARDWARE[name]))
    ppo = list(batches("PPO", *case, environment=HARDWARE[name], params={"actions": [0]*9 + [1]*9}))
    for a, b in zip(pd, ppo, strict=True):
        assert a["phases_ms"] == b["phases_ms"] and a["loads_B"] == b["loads_B"]
    assert (ppo[1]["decode_weight_B"] > 0) == (name == "system1")


def test_reject_mismatched_runs(tmp_path):
    assert environment_path(None, "14b") == "configs/environment.json"
    with pytest.raises(ValueError, match="qwen3"):
        environment_path("system2", "14b")
    cfg = json.loads((ROOT / HARDWARE["system1"]).read_text())
    (tmp_path / "environment_config.json").write_text(json.dumps(cfg))
    (tmp_path / "model_shapes.json").write_text(json.dumps(model_shapes([cfg])))
    with pytest.raises(ValueError, match="identical hardware"):
        ppo_plans(tmp_path, json.loads((ROOT / HARDWARE["system2"]).read_text()), [(4,128,16)])
