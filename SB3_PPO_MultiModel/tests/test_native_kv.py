"""1N4P 原生页表必须与 Python 版产生相同的放置、水位和时间线。"""
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from dops_sb3.execution import HARDWARE, QWEN3, make_evaluator, workload_key
from dops_sb3.serving.device_timeline import Hardware, Timeline
from dops_sb3.serving.env import ServingEnv
from dops_sb3.serving.kv_cache import BLOCK, ROW_BYTES
from dops_sb3.serving.memory_manager import MemoryManager
from dops_sb3.serving.native_kv import NativeMemoryManager, NeedsMigration
from dops_sb3.serving.request_scheduler import Request, Row


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    path = tmp_path_factory.mktemp("kv") / "native.so"
    src = Path(__file__).parents[1] / "dops_sb3/serving/kv_cache_native.c"
    subprocess.run(["cc", "-std=c11", "-O3", "-shared", "-fPIC", str(src), "-o", str(path)], check=True)
    return str(path)


def check_memory(a, b):
    assert a.snapshot() == b.snapshot()
    assert a.weights.entries == b.weights.entries and a.stats == b.stats
    if isinstance(b, NativeMemoryManager):
        b = b.as_python()
    assert a.kv.full_prefix == b.kv.full_prefix
    for x, y in zip(a.kv.blocks, b.kv.blocks):
        assert list(x.items()) == list(y.items())


def test_pinned_order_compaction_and_isolation(lib):
    page = BLOCK*ROW_BYTES
    hw = Hardware(("N",), ("P0", "P1", "P2", "P3"), 4*page, 4*page, 64, 2)
    trace = [Request("a", 0, 64, 1)]
    py = MemoryManager(hw)
    native = NativeMemoryManager.start(py, trace, 1, lib)
    tl1, tl2 = Timeline(hw), Timeline(hw)
    rows = [Row("a", 0, 64, True)]
    for m, tl in [(py, tl1), (native, tl2)]:
        m.kv.append(1, 0, "K", rows, tl)
        m.kv.ensure(0, 0, "K", rows, 0, tl)
        m.finish(set())
    attempt = native.fork()
    attempt.kv.ensure(0, 0, "K", rows, 0, tl2)
    with pytest.raises(NeedsMigration):
        attempt.activate(0, 1, tl2)
    check_memory(py, native)
    for _ in range(50):
        for m, tl in [(py, tl1), (native, tl2)]:
            m.kv.ensure(1, 0, "K", [Row("a", 0, 16, True)], 0, tl)
            m.activate(0, 2*page, tl)
            m.finish(set())
            m.kv.ensure(0, 0, "K", rows, 0, tl)
            m.finish(set())
        check_memory(py, native)
        assert (tl1.bytes, tl1.fence, tl1.end) == (tl2.bytes, tl2.fence, tl2.end)
    assert native.stats["redundant_blocks_evicted"] == 100


@pytest.fixture(scope="module")
def evaluator():
    return make_evaluator(QWEN3[0], environment=HARDWARE["system2_lut32"])


def env(ev, variant, work, **options):
    norm = {workload_key(work):3.5}
    return ServingEnv(variant=variant, environment=HARDWARE["system2_lut32"], workloads=[work],
                      serving=options, evaluators={QWEN3[0]:ev}, normalizations=norm,
                      reward_normalizations=norm)


@pytest.mark.parametrize("variant,pd", [("C7", False), ("C9", False), ("C9", True)])
def test_rollout(lib, monkeypatch, evaluator, variant, pd):
    w = dict(model_variant=QWEN3[0], batch=2, prefill_len=49, decode_len=18, trace_id="mixed",
             requests=[dict(request_id="short", arrival_ms=0, input_length=15, output_length=3),
                       dict(request_id="long", arrival_ms=0, input_length=49, output_length=18)])
    py, native = [env(evaluator, variant, w, chunk=17) for _ in range(2)]
    monkeypatch.delenv("DOPS_1N4P_KV_LIB", raising=False)
    a = py.reset(options={"pd":pd})
    monkeypatch.setenv("DOPS_1N4P_KV_LIB", lib)
    b = native.reset(options={"pd":pd})
    assert isinstance(native.memory, NativeMemoryManager)
    rng = np.random.default_rng(21)
    while True:
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:] and py.traffic == native.traffic
        check_memory(py.memory, native.memory)
        if not py.rows:
            break
        action = rng.integers(2, size=9)
        a, b = py.step(action), native.step(action)
    assert py.metrics() == native.metrics()
    native.reset()
    assert not any(native.memory.kv.blocks)


def test_migration_retry(lib, monkeypatch, evaluator):
    # 迫使一个已提交的独占 KV 页迁移，同时核对失败尝试没有多记一次传输。
    monkeypatch.setenv("DOPS_1N4P_KV_LIB", lib)
    w = dict(model_variant=QWEN3[0], batch=1, prefill_len=1, decode_len=2)
    e = env(evaluator, "C9", w, warm=False)
    page = BLOCK * ROW_BYTES
    hw = replace(e.forwards[QWEN3[0]].hw, npu_bytes=page)
    e.initial[QWEN3[0]] = MemoryManager(hw), 0
    e.reset()
    e.memory.kv.append(0, 0, "K", e.rows, Timeline(hw))
    e.memory.finish(set())

    def execute(rows, action, memory, now, decode):
        tl = Timeline(hw, now)
        memory.activate(0, page, tl)
        return tl

    monkeypatch.setattr(e.forward, "execute", execute)
    assert e._advance([0]*9)
    assert e.counts["forwards"] == e.counts["kv_migrations"] == 1
    assert e.traffic["kv_migrate"] == ROW_BYTES
    assert e.memory.kv.blocks == [{}, {("0", 0, "K", 0):1}]


def test_capacity_retry(lib, monkeypatch):
    monkeypatch.setenv("DOPS_1N4P_KV_LIB", lib)
    ev = make_evaluator(QWEN3[0], environment="tests/fixtures/simulator_tp4.json")
    w = dict(model_variant=QWEN3[0], batch=2, prefill_len=128, decode_len=1)
    e = env(ev, "C7", w, warm=False)
    hw = replace(e.forwards[QWEN3[0]].hw, npu_bytes=201_000_000)
    e.forwards[QWEN3[0]].hw = hw
    e.initial[QWEN3[0]] = MemoryManager(hw), 0
    e.reset()
    assert isinstance(e.memory, NativeMemoryManager)
    assert not e._advance([0]*9)
    assert not e.traffic and e.elapsed_s == 0 and e.memory.used == [0, 0]
    assert len(e.rows) == 1 and e.counts["admission_deferrals"] == 1
    assert e.step([0]*9)[2] and e.counts["forwards"] == 2
