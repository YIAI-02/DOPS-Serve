"""Compare the compiled PP4 path to the reference after every policy decision."""
from pathlib import Path
import subprocess

import numpy as np
import pytest

from dops_sb3.serving.pp_replay import create, options


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    lib = tmp_path_factory.mktemp("pp4") / "pp4.so"
    source = Path(__file__).parents[1] / "dops_sb3/serving/pp4_kernel.c"
    subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                    str(source), "-o", str(lib)], check=True)
    return str(lib)


def pair(monkeypatch, library, w, variant="C9"):
    ref, opt = [create(w, options(), variant) for _ in range(2)]
    monkeypatch.delenv("DOPS_PP4_LIB", raising=False)
    ref.reset(options={"record": True})
    monkeypatch.setenv("DOPS_PP4_LIB", library)
    opt.reset(options={"record": True})
    assert ref.pipe.native is None and opt.pipe.native is not None
    return ref, opt


def compare(ref, opt):
    a, b = ref.pipe, opt.pipe
    assert a.clocks.clocks == b.clocks.clocks
    assert a.clocks.link_tx == b.clocks.link_tx and a.clocks.link_rx == b.clocks.link_rx
    for key in ("peak", "physical", "written", "traffic", "completed", "by_stage",
                "events", "occupied", "serial", "shapes", "history"):
        assert getattr(a, key) == getattr(b, key), key
    assert a.q.history == b.q.history and a.q.scheduled == b.q.scheduled
    assert a.q.results == b.q.results
    for left, right in zip(a.q.flights, b.q.flights, strict=True):
        for key in ("compute_us", "spans", "bytes", "busy", "links"):
            assert getattr(left.timeline, key) == getattr(right.timeline, key), key
        for x, y in zip(left.timeline.intervals, right.timeline.intervals):
            assert list(x) == list(y)
    for stage, (x, y) in enumerate(zip(a._projected, b._projected)):
        assert x.snapshot() == y.snapshot() and x.stats == y.stats
        assert x.weights.entries == y.weights.entries and x.weights.access == y.weights.access
        first = stage*a.hw.layers_per_stage
        stop = min(first+a.hw.layers_per_stage, ref.forward.shape.layer_num)
        for side in (0, 1):
            for name in ("blocks", "full_prefix"):
                original = getattr(x.kv, name)[side]
                grouped = getattr(y.kv, name)[side]
                assert len(original) == (stop-first)*len(grouped)
                for (rid, layer, *tail), value in grouped.items():
                    assert layer == first
                    for i in range(first, stop):
                        assert original[rid, i, *tail] == value


@pytest.mark.parametrize("model,variant", [("123b", "C7"), ("405b", "C9")])
def test_pp4_switch_and_resume(monkeypatch, library, model, variant):
    w = dict(model_variant=model, batch=16, prefill_len=256, decode_len=11)
    ref, opt = pair(monkeypatch, library, w, variant)
    ref.checkpoint_episodes = True
    random = np.random.default_rng(217)
    restarted = None
    for i in range(11):
        action = [i % 2]*9 if i < 4 else random.integers(2, size=9)
        a, b = ref.step(action), opt.step(action)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]
        compare(ref, opt)
        if restarted is not None:
            c = restarted.step(action)
            np.testing.assert_array_equal(c[0], a[0])
            assert c[1:] == a[1:]
            assert restarted.decision_log == ref.decision_log
        if i == 4:
            restarted = create(w, options(), variant)
            restarted.checkpoint_episodes = True
            restarted.resume_episode = ref.sampling_state()
            obs, _ = restarted.reset()
            assert restarted.pipe.native is not None
            np.testing.assert_array_equal(obs, a[0])
            assert restarted.decision_log == opt.decision_log
        if a[2]:
            break
    assert a[2] and ref.metrics() == opt.metrics() == restarted.metrics()
    assert ref.decision_log == opt.decision_log
    assert not any(any(mem.kv.blocks) for mem in opt.pipe._projected)


def test_pp4_cancel_preempt_and_retry(monkeypatch, library):
    w = dict(model_variant="405b", batch=1, prefill_len=512, decode_len=4)
    ref, opt = pair(monkeypatch, library, w)
    for e in (ref, opt):
        p = e.pipe
        initial = p.used
        for _ in range(4):
            rows = p.next_rows()
            assert not p.q.submit(rows, lambda *_: None)
            assert p.submit(rows, [1]*9)
        p.cancel("0")
        assert not p.next_rows() and p.used == initial
    compare(ref, opt)
    w = dict(model_variant="123b", batch=1, prefill_len=5, decode_len=4)
    ref, opt = pair(monkeypatch, library, w)
    for e in (ref, opt):
        p = e.pipe
        initial = p.used
        p.submit(p.next_rows(), [0]*9)
        with pytest.raises(ValueError):
            p.preempt("0")
        assert p.next_rows()[0].history == 5
        p.preempt("0")
        assert p.used == initial
        while rows := p.next_rows():
            assert p.submit(rows, [1]*9)
        assert p.used == initial
    compare(ref, opt)


def test_pp4_pd_stays_on_reference(monkeypatch):
    monkeypatch.setenv("DOPS_PP4_LIB", "/not-loaded-for-pd")
    e = create(dict(model_variant="123b", batch=8, prefill_len=512, decode_len=2), options())
    e.reset(options={"pd": True})
    assert e.pipe.native is None
    while e.rows:
        assert e._advance([0]*9)
    assert not e.scheduler.flights
