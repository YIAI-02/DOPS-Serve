"""Het-Infer 的候选行、分块存储、准入回滚和 PPO 热态奖励。"""
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from dops_sb3.execution import HARDWARE, QWEN3, ROOT, make_evaluator, workload_key
from dops_sb3.serving.device_timeline import Hardware, Timeline
from dops_sb3.serving.env import (ServingEnv, check_pipeline_baselines, decode_group_indices,
                                    prepare_workloads, serving_baselines)
from dops_sb3.serving.kv_cache import ROW_BYTES
from dops_sb3.serving.memory_manager import CapacityError, MemoryManager
from dops_sb3.serving.request_scheduler import Request, RequestScheduler, Row


NPU, PIM = [0]*9, [1]*9
HW = Hardware(tuple(f"NPU{i}" for i in range(4)), tuple(f"PIM{i}" for i in range(4)),
              16*2**30, 8*2**30, 64, 2)


def test_cached_prefix_pin_evict_refill_and_rollback():
    hw = replace(HW, npu_bytes=4*8192)
    tl, mem = Timeline(hw), MemoryManager(hw)
    rows = [Row("a", 0, 64, True)]
    mem.kv.append(1, 0, "K", rows, tl)
    mem.kv.ensure(0, 0, "K", rows, 0, tl)
    mem.finish(set())
    before = mem.snapshot()
    attempt = mem.fork()
    attempt.kv.ensure(0, 0, "K", rows, 0, tl)
    assert not list(attempt.kv.keys(0, redundant=True))
    assert not list(attempt.kv.keys(1))
    with pytest.raises(CapacityError):
        attempt.activate(0, 1, tl)
    attempt.finish(set())
    attempt.activate(0, 2*8192, tl)
    attempt.finish(set())
    assert list(attempt.kv.blocks[0]) == [("a", 0, "K", b) for b in (2, 3)]
    attempt.kv.ensure(0, 0, "K", rows, 0, tl)
    assert list(attempt.kv.blocks[0]) == [("a", 0, "K", b) for b in (2, 3, 0, 1)]
    assert tl.bytes["kv_K"] == 96*ROW_BYTES
    assert attempt.stats["redundant_blocks_evicted"] == 2
    assert mem.snapshot() == before
    mem.kv.ensure(0, 0, "K", rows, 0, tl)
    assert tl.bytes["kv_K"] == 96*ROW_BYTES
    mem.finish({"a"})
    assert not any(mem.kv.full_prefix)


def test_bulk_kv_matches_single_block_eviction_and_migration():
    hw = replace(HW, npu_bytes=5*8192)
    tl, mem = Timeline(hw), MemoryManager(hw)
    mem.kv.append(0, 0, "V", [Row("left", 0, 48, True)], tl)
    mem.kv.ensure(1, 0, "V", [Row("left", 0, 16, True)], 0, tl)
    mem.weight(0, (0, "Q"), 8192+130, 0, tl)
    mem.kv.append(1, 0, "K", [Row("right", 0, 64, True)], tl)
    mem.finish(set())
    # 比较连续 4 块与逐块补齐。先回收冗余副本，再淘汰权重并迁移仍在用的 KV。
    results = []
    for lengths in ([64], [16, 32, 48, 64]):
        m, timeline = mem.fork(), Timeline(hw)
        for length in lengths:
            m.kv.ensure(0, 0, "K", [Row("right", 0, length, True)], 0, timeline)
        results.append((m.snapshot(), m.stats, [list(b.items()) for b in m.kv.blocks], timeline.bytes))
    assert results[0] == results[1]
    assert results[0][1]["kv_migrations"] == 1


@pytest.mark.parametrize("grid", ["fast_qwen3_288", "fast_scale_288"])
@pytest.mark.parametrize("seed", [0, 1])
def test_cost_group_128_coverage(seed, grid):
    workloads = json.loads((ROOT / "configs" / f"{grid}.json").read_text())["train"]
    counts = Counter()
    for turn in range(9):
        seen = set()
        for slot in range(2):
            ids = decode_group_indices(workloads, seed, turn*2 + slot, 128, "cost")
            assert len(ids) == len(set(ids)) == 128
            assert seen.isdisjoint(ids)
            seen.update(ids)
            counts.update(ids)
            models = Counter(workloads[i]["model_variant"] for i in ids)
            assert sorted(models.values()) == [64, 64]
    assert counts == {i:8 for i in range(288)}


def test_arrival_priority_chunking_and_budget():
    queue = RequestScheduler([Request("a", 0, 2, 3), Request("b", .1, 6, 1)], budget=3, chunk=4)
    rows = queue.select(0)
    assert rows == [Row("a", 0, 2, True)]
    queue.complete(rows, 200)
    assert queue.select(200) == [Row("a", 2, 1, True), Row("b", 0, 2, False)]
    queue = RequestScheduler([Request(str(i), 0, 4096, 128) for i in range(16)])
    rows = queue.select(0)
    assert len(rows) == 4 and sum(r.tokens for r in rows) == 512
    assert all(not r.output for r in rows)


@pytest.mark.parametrize("npus", [1, 4])
def test_copy_only_missing_rows_and_release(npus):
    hw = replace(HW, npus=HW.npus[:npus])
    tl, mem = Timeline(hw), MemoryManager(hw)
    rows = [Row("a", 0, 15, True)]
    mem.kv.append(1, 3, "K", rows, tl)
    for _ in range(2):
        mem.kv.ensure(0, 3, "K", rows, 0, tl)
    assert tl.bytes["kv_K"] == 15*ROW_BYTES
    rows = [Row("a", 15, 2, True)]
    mem.kv.append(0, 3, "K", rows, tl)
    mem.kv.ensure(1, 3, "K", rows, 0, tl)
    assert tl.bytes["kv_K"] == 17*ROW_BYTES
    assert mem.used == [65536//npus, 16384]
    assert mem.kv.blocks[0] == mem.kv.blocks[1]
    mem.finish({"a"})
    assert mem.used == [0, 0]


def test_eviction_priority_and_pinned_migration():
    hw = replace(HW, npu_bytes=8192+100)
    tl, mem = Timeline(hw), MemoryManager(hw)
    rows = [Row("a", 0, 1, True)]
    mem.kv.append(0, 0, "K", rows, tl)
    mem.weight(0, (0, "Q"), 100, 0, tl)
    mem.kv.ensure(1, 0, "K", rows, 0, tl)
    mem.finish(set())
    mem.weight(0, (0, "V"), 80, 0, tl)
    assert not mem.kv.blocks[0] and (0, "Q") in mem.weights.entries[0]
    assert mem.stats["redundant_blocks_evicted"] == 1
    mem.weight(0, (0, "W2"), 8192, 0, tl)
    assert (0, "Q") not in mem.weights.entries[0] and (0, "V") in mem.weights.entries[0]
    tiny = replace(HW, npu_bytes=8192)
    tl, mem = Timeline(tiny), MemoryManager(tiny)
    mem.kv.append(0, 0, "V", rows, tl)
    with pytest.raises(CapacityError):
        mem.activate(0, 100, tl)
    mem.finish(set())
    mem.activate(0, 100, tl)
    assert tl.bytes["kv_migrate"] == ROW_BYTES
    assert mem.kv.blocks[1][("a", 0, "V", 0)] == 1 and not mem.kv.blocks[0]


@pytest.fixture(scope="module")
def ev():
    return make_evaluator(QWEN3[0], environment=HARDWARE["system2_lut32"])


def make_env(ev, w, *, pd=1., **options):
    return ServingEnv(variant="C9", environment=None, workloads=[w], serving=options,
                      evaluators={QWEN3[0]:ev}, normalizations={workload_key(w):1.},
                      reward_normalizations={workload_key(w):pd})


def test_cold_and_hot_same_requests(ev):
    w = dict(model_variant=QWEN3[0], batch=1, prefill_len=3, decode_len=1)
    cold = make_env(ev, w, warm=False)
    cold.reset()
    _, _, done, _, info = cold.step(NPU)
    assert done and info["weight_load_B"] == 8045328384
    assert len(cold.memory.weights.entries[0]) == 398
    hot = make_env(ev, w)
    obs, _ = hot.reset()
    np.testing.assert_allclose(obs[7:9], np.divide(hot.memory.used, hot.memory.capacity))
    assert not any(hot.memory.kv.blocks) and hot.warmup_us > 0 and hot.elapsed_s == 0
    _, _, done, _, info = hot.step(NPU)
    assert done and info["weight_load_B"] == 0 and 0 < hot.elapsed_s < cold.elapsed_s
    assert hot.traffic["all_reduce"] == 0
    assert hot.metrics()["ttft_s"] == hot.elapsed_s and hot.metrics()["tpot_s"] is None
    hot.reset()
    assert hot.step(PIM)[-1]["weight_load_B"] == 0
    assert hot.traffic["all_reduce"] > 0
    assert hot.initial[QWEN3[0]][0].used == hot.memory.used


def test_kv_switch_and_residency_are_independent(ev):
    w = dict(model_variant=QWEN3[0], batch=1, prefill_len=16, decode_len=3)
    env = make_env(ev, w)
    env.reset()
    env.step(NPU)
    assert not env.memory.kv.blocks[1] and env.memory.kv.blocks[0]
    # 单独验证逐 forward 的 KV 迁移，允许在同一个 Decode 段中人为更换放置。
    assert env._advance([0,0,0,1,0,0,0,0,0])
    assert env.traffic["kv_K"] == 36*17*ROW_BYTES and env.traffic["kv_V"] == 0
    assert env.traffic["attention_scores"] == 36*32*17*2
    assert env._advance([0,0,0,1,1,0,0,0,0])
    assert env.traffic["kv_K"] == env.traffic["kv_V"] == 36*18*ROW_BYTES
    assert not any(env.memory.kv.blocks) and env.traffic["weight"] == 0


def test_retry_rolls_back_failed_forward():
    ev = make_evaluator(QWEN3[0], environment="tests/fixtures/simulator_tp4.json")
    w = dict(model_variant=QWEN3[0], batch=2, prefill_len=128, decode_len=1)
    env = make_env(ev, w, warm=False)
    tiny = replace(env.forwards[QWEN3[0]].hw, npu_bytes=201_000_000)
    env.forwards[QWEN3[0]].hw = tiny
    env.initial[QWEN3[0]] = MemoryManager(tiny), 0
    env.reset()
    assert not env._advance(NPU)
    assert env.elapsed_s == 0 and env._observation()[5] == pytest.approx(np.log1p(2))
    assert len(env.rows) == 1 and env.memory.used == [0,0] and not env.traffic
    env.reset()
    _, reward, done, _, info = env.step(NPU)
    assert done and info["admission_deferrals"] == 1 and info["forwards"] == 2
    assert info["batch_retries"] == [((256,0), (128,0))]
    assert info["submitted_batch"] == (128,0) and info["composition_retries"] == 1
    assert (info["prefill_decisions"], info["decode_decisions"]) == (1, 0)
    assert reward == pytest.approx(-env.elapsed_s)
    assert 0 < env.memory.peak[0] <= tiny.npu_bytes
    assert env.counts["weights_evicted"] and env.traffic["weight"] > 0


def test_trace_reward_and_first_output(ev):
    w = dict(model_variant=QWEN3[0], trace_id="test", requests=[
        dict(request_id="a", arrival_ms=1, input_length=5, output_length=3),
        dict(request_id="b", arrival_ms=1.1, input_length=1, output_length=1)])
    spec = dict(serving=dict(chunk=2), train=[w], heldout=[])
    prepare_workloads(spec)
    base = serving_baselines(ev, w, spec["serving"])
    pd = base["prefill_npu_decode_pim"]["latency_s"]
    env = make_env(ev, w, pd=pd, **spec["serving"])
    env.reset()
    seen, end = [], []
    total = 0
    while env.scheduler.pending:
        seen.append(env.rows[0].tokens)
        obs, r, done, _, info = env.step(NPU)
        total += r
        assert env.observation_space.contains(obs)
        end.append(env.now)
    assert seen == [2,1,1] and info["forwards"] == 5
    assert (info["prefill_decisions"], info["decode_decisions"]) == (1, 2)
    assert done and total == pytest.approx(-base["all_npu"]["latency_s"]/pd)
    assert info["speedup"] == pytest.approx(-1/total)
    a = next(r for r in env.scheduler.results if r["request_id"] == "a")
    assert a["ttft_us"] == pytest.approx(end[0]-1000)
    assert a["tpot_us"] == pytest.approx((end[-1]-end[0])/2)
    assert not any(env.memory.kv.blocks) and not any(env.memory.workspace)


def test_pd_mixed_single_commit_and_shared_clock(ev):
    w = dict(model_variant=QWEN3[0], trace_id="mixed", requests=[
        dict(request_id="a", arrival_ms=0, input_length=1, output_length=2),
        dict(request_id="b", arrival_ms=0, input_length=2, output_length=1)])
    opts = dict(chunk=1, warm=True)
    prepare_workloads(dict(serving=opts, train=[w], heldout=[]))
    env = make_env(ev, w, **opts)
    env.reset(options={"pd": True})
    env._advance(NPU)
    assert env.decoding() == {"a"} and len(env.rows) == 2
    clock = env.now
    ends = [env.forward.execute([row], bits, env.memory.fork(), clock, dec).end
            for row, bits, dec in zip(env.rows, (PIM, NPU), ({"a"}, set()))]
    tl = env._advance(NPU)
    assert tl.end == pytest.approx(max(ends))
    assert tl.end < sum(ends)-clock
    assert not env.rows and env.counts["forwards"] == 2
    assert [r["finish_us"] for r in env.scheduler.results] == [tl.end, tl.end]
    assert not any(env.memory.kv.blocks) and not any(env.memory.workspace)
    assert env.traffic["kv_K"] == env.traffic["kv_V"] == ROW_BYTES * ev.shape.layer_num

    rates = serving_baselines(ev, w, opts)
    pd = rates["prefill_npu_decode_pim"]
    assert pd["latency_s"] == env.elapsed_s
    assert pd["pd_execution"] == "same_batch" and pd["phase_split"] is False
    env = make_env(ev, w, pd=pd["latency_s"], **opts)
    env.reset()
    obs, reward, done, _, info = env.step(NPU)
    assert done and info["forwards"] == 2
    assert -reward == pytest.approx(rates["all_npu"]["latency_s"]/pd["latency_s"])
    np.testing.assert_allclose(obs[:2], env.busy)
    check_pipeline_baselines({"mixed": rates}, opts)
    for wrong in (dict(phase_split=True), dict(stages=4), dict(latency_s=0)):
        with pytest.raises(ValueError, match="same-batch PD"):
            check_pipeline_baselines({"mixed": dict(rates, prefill_npu_decode_pim=dict(pd, **wrong))}, opts)
    del pd["pd_execution"]
    with pytest.raises(ValueError, match="same-batch PD"):
        check_pipeline_baselines({"mixed": rates}, opts)


def test_pd_mixed_second_group_failure_rolls_back(ev, monkeypatch):
    w = dict(model_variant=QWEN3[0], trace_id="retry", requests=[
        dict(request_id="a", arrival_ms=0, input_length=1, output_length=2),
        dict(request_id="b", arrival_ms=0, input_length=2, output_length=1)])
    prepare_workloads(dict(serving={"chunk":1}, train=[w], heldout=[]))
    env = make_env(ev, w, chunk=1)
    env.reset(options={"pd": True})
    env._advance(NPU)
    before = (env.now, env.memory.snapshot(), env.traffic.copy(), env.scheduler.history.copy())
    execute = env.forward._execute

    def fail_prefill(rows, bits, *args):
        if not bits[0]:
            raise CapacityError("no workspace")
        execute(rows, bits, *args)

    with monkeypatch.context() as patch:
        patch.setattr(env.forward, "_execute", fail_prefill)
        assert env._advance(NPU) is False
    assert before == (env.now, env.memory.snapshot(), env.traffic, env.scheduler.history)
    assert env.counts["forwards"] == env.counts["admission_deferrals"] == 1
    assert [r.request_id for r in env.rows] == ["a"]
    env._advance(NPU)
    env._advance(NPU)
    assert not env.scheduler.pending and env.counts["forwards"] == 3


def test_full_pd_replay_and_chunked_history(ev):
    w = dict(model_variant=QWEN3[0], batch=2, prefill_len=8, decode_len=3)
    pd = serving_baselines(ev, w, {"chunk":4})["prefill_npu_decode_pim"]["latency_s"]
    env = make_env(ev, w, chunk=4, pd=pd)
    env.reset()
    total = sum(env.step(a)[1] for a in (NPU,PIM,PIM))
    assert total == pytest.approx(-1)
    assert env.counts["forwards"] == 4
    assert env.traffic["weight"] == 0 and env.traffic["kv_K"] == 2*8*36*ROW_BYTES
    assert env.forward.cost.request_phase == "decode"


@pytest.mark.parametrize("length,stride", [(1,1), (16,1), (17,2), (64,4), (128,8), (256,16), (257,17),
                                            (512,32), (1024,64), (2048,128), (4096,256), (4097,256)])
def test_decode_interval(length, stride):
    from dops_sb3.serving.env import decode_interval
    assert decode_interval(length) == stride


@pytest.mark.parametrize("seed", [0, 1])
def test_decode_group_coverage(seed):
    workloads = json.loads((ROOT / "configs/fast_qwen3_288.json").read_text())["train"]
    counts = Counter()
    for turn in range(3):
        lengths = []
        for slot in range(6):
            indices = decode_group_indices(workloads, seed, turn * 6 + slot, 32)
            assert len(set(indices)) == len(indices) == 32
            counts.update(indices)
            batch = [workloads[i] for i in indices]
            length, = {w["decode_len"] for w in batch}
            lengths.append(length)
            assert sorted(Counter(w["model_variant"] for w in batch).values()) == [16,16]
        assert sorted(lengths) == [64,256,512,1024,2048,4096]
    assert counts == {i:2 for i in range(288)}


@pytest.mark.parametrize("group_by", ["decode", "cost"])
def test_decode_group_resume(ev, group_by):
    workloads = [dict(model_variant=QWEN3[0], batch=b, prefill_len=8, decode_len=d)
                 for d in (64,256) for b in (1,4)]
    opts = dict(variant="C9", environment=None, workloads=workloads, serving={}, decode_group=(0,1,2), group_by=group_by,
                evaluators={QWEN3[0]:ev}, normalizations={}, checkpoint_episodes=True,
                reward_normalizations={workload_key(w):1. for w in workloads})
    env = ServingEnv(**opts)
    env.reset(seed=1)
    obs = env.step(NPU)[0]
    copy = ServingEnv(**opts, resume_episode=env.sampling_state())
    np.testing.assert_array_equal(copy.reset()[0], obs)
    assert env.next_episode == copy.next_episode == 1
    for _ in range(6):
        assert env.reset()[1] == copy.reset()[1]


def test_mixed_prefill_then_decode_segments(ev):
    w = dict(model_variant=QWEN3[0], batch=8, prefill_len=512, decode_len=64)
    env = make_env(ev, w, pd=2.)
    env.checkpoint_episodes = True
    env.reset()
    for i, expected in enumerate([*range(9, 70, 4), 72]):
        start = env.now
        _, reward, done, _, info = env.step(NPU if i == 0 else PIM)
        assert env.counts["forwards"] == expected
        assert reward == pytest.approx(-(env.now-start)*1e-6/2)
        assert done == (i == 16)
        if not done:
            assert len(env.decoding()) == len(env.rows)
    assert (info["prefill_decisions"], info["decode_decisions"]) == (1, 16)
    assert env.sampling_state()["actions"] == [NPU] + [PIM]*16
    assert len(env.scheduler.results) == 8 and env.traffic["weight"] == 0


def test_segment_resume(ev):
    w = dict(model_variant=QWEN3[0], batch=1, prefill_len=257, decode_len=34)
    env = make_env(ev, w)
    env.checkpoint_episodes = True
    env.reset(seed=12)
    env.step(NPU)
    obs = env.step(PIM)[0]
    assert env.counts["forwards"] == 6
    copy = make_env(ev, w)
    copy.resume_episode = env.sampling_state()
    np.testing.assert_array_equal(copy.reset()[0], obs)
    assert copy.now == env.now and copy.memory.used == env.memory.used
    for bits in [NPU, PIM]*5:
        assert copy.step(bits)[1:] == env.step(bits)[1:]
    assert env.counts["forwards"] == 36


def test_late_prefill_interrupts_decode(ev):
    # 第二条请求在纯 Decode 期间到达。新混合批次需要新的 Prefill 决策。
    w = dict(model_variant=QWEN3[0], trace_id="late", requests=[
        dict(request_id="a", arrival_ms=0, input_length=8, output_length=18),
        dict(request_id="b", arrival_ms=0, input_length=4, output_length=2)])
    prepare_workloads(dict(serving={}, train=[w], heldout=[]))
    probe = make_env(ev, dict(model_variant=QWEN3[0], batch=1, prefill_len=8, decode_len=18))
    probe.reset()
    probe.step(NPU)
    w["requests"][1]["arrival_ms"] = probe.now/1000 + .001
    env = make_env(ev, w)
    env.reset()
    env.step(NPU)
    env.step(PIM)
    assert env.counts["forwards"] == 2 and len(env.rows) == 2
    env.step(NPU)
    while env.scheduler.pending:
        _, _, done, _, info = env.step(PIM)
    assert done and (info["prefill_decisions"], info["decode_decisions"]) == (2, 9)


def test_reclaim_insertion_order_after_unpin():
    hw = replace(HW, npu_bytes=3*8192)
    tl, mem = Timeline(hw), MemoryManager(hw)
    for rid in "abc":
        rows = [Row(rid, 0, 1, True)]
        mem.kv.append(0, 0, "K", rows, tl)
        mem.kv.ensure(1, 0, "K", rows, 0, tl)
    mem.kv.unpin()
    for _ in range(2):
        assert [k[0] for k in mem.kv.keys(0, redundant=True)] == ["a","b","c"]
    # 最老的 a 正在被消费，第一次回收 b。解锁后按原插入顺序回收 a。
    mem.kv.ensure(0, 0, "K", [Row("a", 0, 1, True)], 0, tl)
    mem.weight(0, (0,"Q"), 8192, 0, tl)
    assert [k[0] for k in mem.kv.blocks[0]] == ["a","c"]
    mem.kv.unpin()
    mem.weight(0, (0,"K"), 8192, 0, tl)
    assert [k[0] for k in mem.kv.blocks[0]] == ["c"]
    assert mem.stats["redundant_blocks_evicted"] == 2


def test_chunk_queries_include_past_kv(ev):
    from copy import copy

    node = copy(ev.compiler.dag.nodes["L0_QK_s0"])
    node.attrs = dict(node.attrs, query_start=128, kv_len=160)
    cost = ev.initial.scheduler.cost
    assert cost._attention_pairs(node, 32, "prefill", causal=True) == 32*128 + 32*33//2
    assert cost._attention_pairs(node, 160, "decode", causal=True) == 160


def test_pressure_reloads_real_weights(ev):
    w = dict(model_variant=QWEN3[0], batch=1, prefill_len=1, decode_len=2)
    from dops_sb3.serving.env import prime

    env = make_env(ev, w)
    f = env.forwards[QWEN3[0]]
    f.hw = replace(f.hw, pim_bytes=512*2**20)
    env.initial[QWEN3[0]] = prime(f)
    env.reset()
    env.step(PIM)
    before = env.traffic["weight"]
    env.step(PIM)
    assert env.traffic["weight"] > before > 0 and env.counts["weights_evicted"] > 0
    assert env.memory.peak[1] <= f.hw.pim_bytes


@pytest.mark.parametrize("variant,width", [("C7", 7), ("C9", 9), ("C7_plus2", 9), ("C9_plus2", 11)])
@pytest.mark.parametrize("scale", [False, True])
def test_hetinfer_observation_and_heads(ev, tmp_path, variant, width, scale):
    from dops_sb3.execution import SCALE_MODELS
    import torch
    from stable_baselines3 import PPO
    from dops_sb3.model_head_policy import ModelHeadPolicy
    from dops_sb3.serving.export_hetinfer import export_head

    w = dict(model_variant=QWEN3[0], batch=4, prefill_len=32, decode_len=2)
    env = ServingEnv(variant=variant, environment=None, workloads=[w], serving={},
                     evaluators={QWEN3[0]:ev}, normalizations={}, reward_normalizations={workload_key(w):1.})
    obs, _ = env.reset()
    assert obs.shape == (width + 1,)
    np.testing.assert_allclose(obs[:7], [0, 0, *np.log1p([0,32,2,4]), 0])
    bits = [0,1,0,0,1,0,0,1,0]
    after, reward, *_ = env.step(bits)
    np.testing.assert_allclose(after[:7], [*env.busy, *np.log1p([32,32,2,4]), 1])
    if variant.endswith("_plus2"):
        np.testing.assert_allclose(obs[-3:-1], np.log1p([128,0]))
        np.testing.assert_allclose(after[-3:-1], np.log1p([0,4]))
    if variant in ("C9", "C9_plus2"):
        np.testing.assert_allclose(after[7:9], np.divide(env.memory.used, env.memory.capacity))
        assert np.all(after[7:9] >= obs[7:9]) and np.any(after[7:9] > obs[7:9])
    env.reward_normalizations[workload_key(w)] = 2.
    env.reset()
    changed, new_reward, *_ = env.step(bits)
    assert new_reward == pytest.approx(reward / 2)
    np.testing.assert_array_equal(after, changed)

    order = SCALE_MODELS if scale else QWEN3
    trained = PPO(ModelHeadPolicy, env, device="cpu", seed=0,
                  policy_kwargs=dict(head_count=len(order), net_arch=dict(pi=[8,8], vf=[8,8])))
    x = np.stack([obs, after])
    for head, name in enumerate(order):
        x[:, -1] = head
        path = tmp_path / f"{name}.zip"
        export_head(trained, name, path)
        frozen = PPO.load(path, device="cpu")
        assert frozen.observation_space.shape == (width,)
        assert frozen.action_space == env.action_space
        with torch.no_grad():
            a, v, _ = trained.policy(torch.as_tensor(x), deterministic=True)
            b, u, _ = frozen.policy(torch.as_tensor(x[:, :-1]), deterministic=True)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(v, u)
            torch.testing.assert_close(trained.policy.get_distribution(torch.as_tensor(x)).distribution.logits,
                                       frozen.policy.get_distribution(torch.as_tensor(x[:, :-1])).distribution.logits)


@pytest.mark.parametrize("hardware", ["system1_lut32", "system2_lut32"])
def test_c7_c9_same_segment_and_active_batch(hardware):
    w = dict(model_variant=QWEN3[0], batch=8, prefill_len=129, decode_len=19)
    ev = make_evaluator(QWEN3[0], environment=HARDWARE[hardware])
    opts = dict(environment=HARDWARE[hardware], workloads=[w], serving={}, evaluators={QWEN3[0]:ev},
                normalizations={}, reward_normalizations={workload_key(w):2.})
    a, b = (ServingEnv(variant=v, **opts) for v in ("C7","C9"))
    x, y = a.reset()[0], b.reset()[0]
    assert len(a.rows) == 4
    np.testing.assert_allclose(x[:7], [0,0,*np.log1p([0,129,19,8]),0])
    np.testing.assert_array_equal(x[:7], y[:7])
    ref = ServingEnv(variant="C7", **opts)
    ref.reset()
    cumulative = 0.
    for bits in [NPU] + [PIM, NPU]*4 + [PIM]:
        x, reward, done, _, info = a.step(bits)
        y, other, *rest = b.step(bits)
        assert other == reward and info == rest[-1]
        np.testing.assert_array_equal(x[:7], y[:7])
        np.testing.assert_allclose(y[7:9], np.divide(b.memory.used, b.memory.capacity))
        cumulative -= reward
        assert cumulative == pytest.approx(a.elapsed_s / 2)
        start = ref.now
        busy = np.zeros(2)
        while ref.counts["forwards"] < a.counts["forwards"]:
            tl = ref._advance(bits)
            busy += [np.mean([tl.busy[d] for d in ranks]) for ranks in (tl.hw.npus, tl.hw.pims)]
        np.testing.assert_allclose(x[:2], busy/(ref.now-start))
    assert done and not any(b.memory.workspace)
    np.testing.assert_array_equal(y[7:9], b.reset()[0][7:9])


def test_archived_simulator_timing():
    ev = make_evaluator(QWEN3[0], environment="tests/fixtures/simulator_tp4.json")
    from dops_sb3.serving.forward import Forward

    f = Forward(ev)
    assert f.hw.bandwidth == 128 and f.hw.launch == 1
    assert f.cost.matmul_utilization["npu"]["bandwidth"] == .7
    assert f.cost.fast_model["launch_us"]["pim"] == 0
    assert f.measured_us("Q", 0, 4) == pytest.approx(25380/940)
    assert f.measured_us("W3", 0, 128) == pytest.approx(60506/940)
    assert f.measured_us("W1", 0, 512) is None
    assert f.measured_us("W1", 1, 4) is None
    # 16 行来自独立的 PyTorchSim 核对，没有用于建表。
    for op, cycles in dict(Q=25912, K=8950, O=26801, W1=52773, W2=52449).items():
        assert f.measured_us(op, 0, 16) == pytest.approx(cycles/940, rel=.03)
    # 512 行在表外，增量不得重复读取整份权重和重复启动。
    large = f.profile([Row(str(i),0,128,True) for i in range(4)], set())
    for op, cycles in dict(Q=68015, K=27039, O=66582, W1=169069, W2=178914).items():
        assert large(op, 0, 512)[0] == pytest.approx(cycles/940, rel=.11)
    rows = [Row(str(i),128,1,True) for i in range(4)]
    decode = {r.request_id for r in rows}
    profile = f.profile(rows, decode)
    per_node = f.profile(rows, decode, individual=True)
    for side in (0, 1):
        for op in ("QK", "Softmax", "SV"):
            assert profile(op, side, 4)[0] == pytest.approx(4*profile(op, side, 4, (1,128,True))[0])
        for op, extra in (("Q","Q_norm_rope"), ("K","K_norm_rope"), ("O","Reduce"), ("W2","Reduce")):
            assert per_node(op, side, 4)[0] == pytest.approx(profile(op, side, 4)[0] + f.measured_us(extra, side, 4))


@pytest.mark.parametrize("grid", ["qwen3", "scale"])
def test_mixed_grid_and_source_separation(grid):
    fixed = json.loads((ROOT / f"configs/fast_{grid}_288.json").read_text())
    spec = json.loads((ROOT / f"configs/fast_{grid}_mixed.json").read_text())
    assert spec["train"][:288] == fixed["train"] and spec["serving"] == fixed["serving"]
    prepare_workloads(spec)
    models = {w["model_variant"] for w in fixed["train"]}
    assert len(models) == 2
    for name in models:
        seen, ids = set(), {}
        for part, count, synthetic in (("train", 232, 64), ("heldout", 14, 8)):
            tasks = [w for w in spec[part] if w["model_variant"] == name]
            assert len(tasks) == count
            ids[part] = set()
            for w in tasks:
                if "trace_id" not in w:
                    continue
                rows = w["requests"]
                key = tuple((r["arrival_ms"],r["input_length"],r["output_length"]) for r in rows)
                assert key not in seen and key == tuple(sorted(key, key=lambda x:x[0]))
                seen.add(key)
                fields = w["trace_id"].split("_")
                if fields[1] == "burstgpt":
                    assert len(rows) == (64 if part == "train" else 128)
                    ids[part].update((fields[1], r["request_id"]) for r in rows)
                else:
                    synthetic -= 1
            assert not synthetic
        assert len(ids["train"]) == 512 and len(ids["heldout"]) == 256
        assert not ids["train"].intersection(ids["heldout"])
    indices = [decode_group_indices(spec["train"], 0, step, 128, "cost") for step in range(6)]
    assert all(len(set(batch)) == 128 for batch in indices)
    assert set(np.concatenate(indices)) == set(range(464))


def test_mixed_limit_tail_and_resume(ev):
    w = dict(model_variant=QWEN3[0], trace_id="tail", requests=[
        dict(request_id="a", arrival_ms=0, input_length=32, output_length=22),
        dict(request_id="b", arrival_ms=0, input_length=1281, output_length=1)])
    prepare_workloads(dict(serving={},train=[w],heldout=[]))
    opts = dict(variant="C7_plus2", environment=None, workloads=[w], serving={}, evaluators={QWEN3[0]:ev},
                normalizations={}, reward_normalizations={workload_key(w):2.}, checkpoint_episodes=True)
    env = ServingEnv(**opts, mixed_refresh=True)
    env.reset()
    obs, reward, *_ = env.step(NPU)
    np.testing.assert_allclose(obs[-3:-1], np.log1p([128,1]))
    assert env.counts["forwards"] == 1
    obs, r, _, _, info = env.step(NPU)
    assert env.counts["forwards"] == 9 and info["trigger"] == "mixed_enter"
    reward += r
    copy = ServingEnv(**opts, mixed_refresh=True, resume_episode=env.sampling_state())
    np.testing.assert_array_equal(copy.reset()[0], obs)
    reasons = []
    while env.rows:
        obs, r, done, _, info = env.step(NPU)
        other = copy.step(NPU)
        np.testing.assert_array_equal(other[0], obs)
        assert other[1] == r and other[-1] == info
        reward += r
        reasons.append(info["trigger"])
    assert reasons[:3] == ["mixed_limit", "mixed_prefill_change", "mixed_exit"]
    assert (info["mixed_forwards"], info["mixed_decisions"], info["max_mixed_reuse"]) == (10,3,8)
    old = ServingEnv(**opts)
    old.reset()
    while old.rows:
        old.step(NPU)
    assert old.elapsed_s == env.elapsed_s and reward == pytest.approx(-env.elapsed_s/2)
    assert old.mixed["mixed_decisions"] == 0 and old.mixed["max_mixed_reuse"] == 10


def test_mixed_anchor_and_submitted_composition(ev):
    env = make_env(ev, dict(model_variant=QWEN3[0], batch=3, prefill_len=128, decode_len=32))
    env.reset()
    env.mixed_refresh = True
    env.phase, env.decision_batch, env.segment_mixed = "mixed", (128,1), 1
    for size, trigger in [(96,None), (65,None), (64,"mixed_prefill_change"), (1,"mixed_prefill_change")]:
        env.rows = [Row("0",128,1,True), Row("1",128-size,size,True)]
        assert env._batch_composition() == (size,1)
        assert env._mixed_trigger() == trigger
    env.rows = [Row("0",128,1,True), Row("1",0,128,True), Row("2",128,1,True)]
    assert env._mixed_trigger() == "mixed_decode_change"


def test_interleaved_sampling_verification():
    from dops_sb3.verify_run import check_sampling
    grid = [dict(model_variant=QWEN3[0], batch=b, prefill_len=32, decode_len=8) for b in (1,2,3,4)]
    rows = []
    for rank, ep in [(1,0), (1,1), (0,0), (1,2), (0,1)]:
        i = decode_group_indices(grid, 1, ep, 2, "cost")[rank]
        rows.append(dict(env_rank=rank, local_episode=ep, workload=workload_key(grid[i])))
    exp = dict(seed=1, sampling="cost")
    check_sampling(rows, grid, exp, 2, False)
    rows[-1]["workload"] = "wrong"
    with pytest.raises(AssertionError):
        check_sampling(rows, grid, exp, 2, False)

@pytest.mark.parametrize("grid", ["qwen3", "scale"])
def test_mixed_eval_logging(grid, tmp_path, monkeypatch):
    import csv
    from types import SimpleNamespace
    from stable_baselines3.common.logger import configure
    from dops_sb3 import train

    spec = json.loads((ROOT / f"configs/fast_{grid}_mixed.json").read_text())
    prepare_workloads(spec)
    rows = spec["train"]
    results = {workload_key(w): dict(w, latency_s=1., reward=-1.) for w in rows}
    monkeypatch.setattr(train, "evaluate_workloads", lambda *args: dict(
        reward=-1., normalized_latency=1., workloads=results))
    logger = configure(str(tmp_path), ["stdout", "csv"])
    cb = train.WorkloadEvalCallback(None, rows, tmp_path)
    cb.model = SimpleNamespace(logger=logger, _n_updates=0, save=lambda path: None)
    cb.parent = SimpleNamespace(complete_episodes=0)
    cb.num_timesteps = 66816
    assert cb._on_step()
    logger.close()
    with (tmp_path / "progress.csv").open() as f:
        logged = next(csv.DictReader(f))
    assert len(results) == 464
    assert all(float(logged[f"eval/{key}/latency_s"]) == 1. for key in results)
