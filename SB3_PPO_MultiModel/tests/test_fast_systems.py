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
    npus = [cluster.devices[n] for n in ev.compiler.npus]
    pims = [cluster.devices[n] for n in ev.compiler.pims]
    npu = npus[0]
    assert ev.compiler.devices == ev.compiler.npus + ev.compiler.pims
    assert len(pims) == 4 and ev.config["tp_qkv_effective"] == ev.config["tp_ffn_effective"] == 4
    assert cost.npu_backend == "fast" and cost.pim_fast_mode
    if name.startswith("system1"):
        assert len(npus) == 1 and (cost.dtype, npu.tflops) == ("fp16", 70)
        assert sum(p.tflops for p in pims) == pytest.approx(2.4576)
        assert all(p.freq_ghz == .3 for p in pims)
        npu_bw, pim_bw = 204, 153.6
        capacity = 1_800_000_000 if name == "system1" else 8 * 2**30
    else:
        assert ev.compiler.npus == tuple(f"PyTorchSim_NPU{i}" for i in range(4))
        assert cost.dtype == "bf16"
        assert all((d.tflops, d.mem_capacity_GB, d.freq_ghz) == (61.60384, 16, .94) for d in npus)
        assert sum(p.tflops for p in pims) == pytest.approx(3.6192256)
        assert all(p.freq_ghz == .8836 and p.arch == "ATLAS_8ch" for p in pims)
        npu_bw, pim_bw, capacity = 240, 512, 8 * 2**30
    for dev in npus:
        assert cost.mem_time(npu_bw * 1e9, dev) == pytest.approx(1 / .9)
    for i, pim in enumerate(pims):
        rank_npu = npus[0] if len(npus) == 1 else npus[i]
        assert ev.compiler.shard_devices[i] == (rank_npu.name, pim.name)
        for op in ("Q", "QK", "SV", "FFN_W1", "FFN_W2", "FFN_W3", "LM_HEAD"):
            node = ev.compiler.dag.nodes[("" if op == "LM_HEAD" else "L0_") + f"{op}_s{i}"]
            allowed = [dev.name for dev in (*npus, *pims) if scheduler._node_allowed_on(node, dev)]
            assert allowed == [rank_npu.name, pim.name]
    for p in pims:
        assert cost.pim_mem_time(int(pim_bw * 1e9), 0, p) == pytest.approx(1 / .9)
        assert scheduler.buffer.pim_state[p.name].limit_bytes == capacity
    link = 128
    assert scheduler.comm.reserve("CPU0", "PIM0", link * 1000, 0) == pytest.approx((0, 2e-6))
    start, _ = scheduler.comm.reserve(npu.name, "PIM1", link * 1000, 0)
    assert start == pytest.approx(2e-6 if name.startswith("system1") else 0)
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
    for i in range(4):
        assert plan[f"L0_SV_s{i}"] == plan[f"L0_FFN_W1_s{i}"] == f"PyTorchSim_NPU{i}"
        assert plan[f"L0_K_write_s{i}"] == plan[f"L0_V_write_s{i}"] == f"PIM{i}"
    cost = ev.initial.clone().scheduler.cost
    cost.configure_requests("prefill", [RequestShape(str(i), 128, 0) for i in range(4)])
    assert cost.estimate_flops(graph.nodes["LM_HEAD_s3"], 4, 128, "prefill") == 2 * hidden * 151936


@pytest.mark.parametrize("phase,q,past", [("prefill", 128, 0), ("decode", 1, 128)])
def test_roofline_utilization_and_launch(system, phase, q, past):
    name, ev = system
    sched = ev.initial.clone().scheduler
    cost = sched.cost
    cost.configure_requests(phase, [RequestShape(str(i), q, past) for i in range(4)])
    node = ev.compiler.dag.nodes["L1_FFN_W1_s2"]
    flops = 2 * 4 * q * 2560 * 2432
    data = node.weight_size + 2 * 4 * q * (2560 + 2432)
    for devname in ev.compiler.devices:
        dev = sched.cluster.devices[devname]
        launch = 1e-6 if dev.type == "npu" else (0 if name == "system2_lut32" else 10e-6)
        compute, bandwidth = {
            ("system1_lut32", "npu"): (.8, .9),
            ("system1_lut32", "pim"): (.5, .9),
            ("system2_lut32", "npu"): (.8, .7),
            ("system2_lut32", "pim"): (.95, .9),
        }.get((name, dev.type), (.9, .9))
        stage = cost.weighted_compute_stage(node, dev, sched.label, 4, q + past, phase, resident_weight_fmt="ND")
        assert stage.b1_s == pytest.approx(data / (dev.mem_bw_GBs * 2**30 * bandwidth))
        assert stage.b2_s == pytest.approx(flops / (dev.tflops * 1e12 * compute))
        assert stage.launch_overhead_s == pytest.approx(launch)
        assert stage.total_s == pytest.approx(max(stage.b1_s, stage.b2_s) + launch)
        matrices = ("L1_Q_s0", "L1_K_s0", "L1_V_s0", "L1_O_s0", "L1_QK_s0", "L1_SV_s0",
                    "L1_FFN_W1_s2", "L1_FFN_W2_s0", "L1_FFN_W3_s0", "LM_HEAD_s0")
        for nid in (*matrices, "L1_LN", "L1_Softmax_s0", "L1_SwiGLU_s0", "L1_Add1"):
            op = ev.compiler.dag.nodes[nid]
            uc, um = (compute, bandwidth) if nid in matrices else (.9, .9)
            f = cost.estimate_flops(op, 4, q + past, phase)
            rd, wr = cost.estimate_activation_bytes(op, 4, q + past, phase)
            t_compute = f / (dev.tflops * 1e12 * uc)
            if name.endswith(("_vector32", "_lut32")) and phase == "decode" and op.name.upper() in ("LN", "SOFTMAX", "SWIGLU"):
                # 4B、BS4、KV129，按每个实际 TP4 分片计时，单位为微秒。
                expected = {
                    ("system1_vector32", "npu"): (5.826461, 7.179786, 5.905533),
                    ("system1_vector32", "pim"): (21.111493, 41.073957, 23.114588),
                    ("system2_vector32", "npu"): (2.382910, 3.273200, 2.411123),
                    ("system2_vector32", "pim"): (0.640051, 0.328868, 0.713041),
                    ("system1_lut32", "npu"): (5.826461, 7.179786, 5.905533),
                    ("system1_lut32", "pim"): (20.69666667, 41.073957, 22.01333333),
                    ("system2_lut32", "npu"): (2171 / 940, 2319 / 940, 2078 / 940),
                    ("system2_lut32", "pim"): (532 / 883.6, 308 / 883.6, 644 / 883.6),
                }
                index = ("LN", "SOFTMAX", "SWIGLU").index(op.name.upper())
                t_compute = expected[name, dev.type][index] * 1e-6
            t_memory = (rd + wr + op.weight_size) / (dev.mem_bw_GBs * 2**30 * um)
            actual = cost.node_device_cost(op, dev, sched.label, 4, q + past, phase)
            assert actual == pytest.approx(max(t_compute, t_memory) + launch)


@pytest.mark.parametrize("hardware,extra", [("system1_lut32", 0), ("system2_lut32", 3)])
@pytest.mark.parametrize("variant,width", [("A", 21), ("B", 27), ("C", 12), ("D", 19), ("C8", 11), ("C22", 25)])
def test_tp4_observation_and_reward(hardware, extra, variant, width):
    workload = dict(model_variant=QWEN3[0], batch=1, prefill_len=8, decode_len=1)
    ev = make_evaluator(environment=HARDWARE[hardware])
    if variant not in ("B", "D"):
        width += extra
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
        if env.phase == "decode" and not done and env.operator_index == 0 and variant in ("B", "D", "C22"):
            offset = len(ev.compiler.devices) + 5 if variant == "C22" else 1
            np.testing.assert_array_equal(obs[offset:offset + 14], [1] * 7 + [0] * 7)
    assert done and -rewards == pytest.approx(info["latency_s"])
    assert info["latency_s"] == pytest.approx(full_replay(ev, [[0]*9, [1]*9], 8, 1, 1).now)


@pytest.mark.parametrize("size,h,gamma,alpha", [
    ("4b", 4, 1.0, 0), ("8b", 6, .1, .35), ("14b", 5, .575, .45),
])
def test_system2_fixed_prefill_and_decode_ranks(tmp_path, size, h, gamma, alpha):
    from dops_sb3.bifocal_resident import propose

    for hw in ("system2", "system2_lut32"):
        params = json.loads((ROOT / f"configs/fast_bifocal/{hw}_{size}.json").read_text())["Bifocal"]
        assert params == {"fixed_prefill": True, "rank_first_decode": True, "h": h, "gamma": gamma,
                          "lambda": 0, "plan_hint_max": 1, "eta": 0, "amort_alpha": alpha}
    cfg = json.loads((ROOT / HARDWARE["system2_lut32"]).read_text())
    cfg["model_variant"] = f"qwen3-{size}"
    path = tmp_path / "env.json"
    path.write_text(json.dumps(cfg))
    ev = make_evaluator(environment=path)
    plans, info = propose((1, 128, 1), params, path)
    assert plans[0] == SharedPlacement(ev).plan([0] * 9)
    assert info["score_calls"]["lookahead"] > 0
    mapping = plans[1]["device_by_node"]
    for nid, (_, shard) in SharedPlacement(ev).rules.items():
        node = ev.compiler.dag.nodes[nid]
        if "head_shard" in node.attrs or "ffn_shard" in node.attrs:
            assert mapping[nid] in (f"PyTorchSim_NPU{shard}", f"PIM{shard}")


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


def test_decode_vector_groups_and_final_norm():
    ev = make_evaluator("qwen3-4b", environment=HARDWARE["system1_vector32"])
    scheduler = ev.initial.clone().scheduler
    cost = scheduler.cost
    npu = scheduler.cluster.devices[ev.compiler.devices[0]]
    cost.configure_requests("decode", [RequestShape(str(i), 1, 128) for i in range(16)])
    last = ev.compiler.dag.nodes["FinalNorm"]
    t = cost.weighted_compute_stage(last, npu, scheduler.label, 16, 129, "decode", resident_weight_fmt="ND")
    assert t.total_s * 1e6 == pytest.approx(1 + 6.992690)
    # 不同 KV 长度各发一次 Softmax，每组四个请求、每个分片八个头。
    cost.configure_requests("decode", [RequestShape(str(i), 1, 128 if i < 4 else 2048) for i in range(8)])
    sm = ev.compiler.dag.nodes["L1_Softmax_s0"]
    t = cost.node_device_cost(sm, npu, scheduler.label, 8, 2049, "decode")
    assert t * 1e6 == pytest.approx(1 + 7.179786 + 1 + 8.874190)


def test_decode_lut_cycles_interpolation_and_mixed_lengths():
    ev = make_evaluator("qwen3-4b", environment=HARDWARE["system2_lut32"])
    sched = ev.initial.clone().scheduler
    cost = sched.cost
    npu, pim = [sched.cluster.devices[name] for name in ev.compiler.shard_devices[0]]
    sm = ev.compiler.dag.nodes["L1_Softmax_s0"]

    # 相邻长度落在两个 PyTorchSim 表中。每个等长组各计一次启动。
    cost.configure_requests("decode", [RequestShape(str(i), 1, 4095 + i // 4) for i in range(8)])
    for dev, cycles, mhz, launch in [(npu, 4829 + 20847, 940, 1), (pim, 6044 + 6089, 883.6, 0)]:
        t = cost.node_device_cost(sm, dev, sched.label, 8, 4097, "decode")
        assert t * 1e6 == pytest.approx(cycles / mhz + 2 * launch)

    # BS6、KV192 分别位于 BS4/8 和 KV129/255 中点，ATLAS 用普通插值。
    cost.configure_requests("decode", [RequestShape(str(i), 1, 191) for i in range(6)])
    t = cost.node_device_cost(sm, pim, sched.label, 6, 192, "decode")
    assert t * 1e6 == pytest.approx((308 + 465 + 469 + 770) / 4 / 883.6)
    norm = ev.compiler.dag.nodes["FinalNorm"]
    t = cost.weighted_compute_stage(norm, npu, sched.label, 6, 192, "decode", resident_weight_fmt="ND")
    assert t.total_s * 1e6 == pytest.approx(1 + (2171 + 2254) / 2 / 940)


def test_decode_lut_310p3_uses_reference_us():
    ev = make_evaluator("qwen3-4b", environment=HARDWARE["system1_lut32"])
    sched = ev.initial.clone().scheduler
    npu = sched.cluster.devices[ev.compiler.devices[0]]
    sched.cost.configure_requests("decode", [RequestShape("0", 1, 128)])
    t = sched.cost.node_device_cost(ev.compiler.dag.nodes["L1_LN"], npu, sched.label, 1, 129, "decode")
    assert t * 1e6 == pytest.approx(1 + (5.70914307 + 5.72307965) / 2)
