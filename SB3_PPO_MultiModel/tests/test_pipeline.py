"""Scale serving. Check the PP4 schedule against independent single-microbatch replays."""
from collections import Counter
from dataclasses import replace

import pytest

from dops_sb3.execution import HARDWARE, make_evaluator, workload_key
from dops_sb3.serving.env import ServingEnv, prime
from dops_sb3.serving.forward import Forward
from dops_sb3.serving.request_scheduler import Row, microbatches


@pytest.fixture(scope="module", params=["123b", "405b"])
def scale(request):
    name = request.param
    return name, make_evaluator(name, environment=HARDWARE["system2_scale"])


def test_split():
    rows = list(range(10))
    assert list(microbatches(rows, 4)) == [rows[:3], rows[3:6], rows[6:8], rows[8:]]
    assert list(microbatches(rows[:1], 4)) == [[0]]


@pytest.mark.parametrize("action", ["000000000", "000110000", "111111111"])
def test_pipeline(scale, action):
    _, ev = scale
    f = Forward(ev)
    assert f.hw.microbatches == 4
    mem, _ = prime(f)
    rows = [Row(str(i), 0, 16, True) for i in range(8)]
    tl = f.execute(rows, [0]*9, mem, 0, set())
    mem.finish(set())
    start = tl.end
    rows = [Row(r.request_id, 16, 1, True) for r in rows]
    bits = list(map(int, action))
    actual = mem.fork()
    tl = f.execute(rows, bits, actual, start, {r.request_id for r in rows})
    assert len(tl.spans) == 16
    assert tl.bytes["pipeline"] == 3*2*8*f.shape.dim
    assert tl.bytes["weight"] == 0
    assert [r for part, _ in tl.completions for r in part] == rows

    # Execute the very same four microbatches with no overlap. Rebuild the
    # earliest start of each stage from these isolated durations and link time.
    f.hw = replace(f.hw, microbatches=1)
    tolerance = 1e-4  # microseconds, including accumulation over 126 layers
    serial = start
    free = [start]*4
    traffic, busy = Counter(), Counter()
    for i, part in enumerate(microbatches(rows, 4)):
        one = f.execute(part, bits, mem, serial, {r.request_id for r in part})
        mem.finish(set())
        traffic.update(one.bytes)
        busy.update(one.busy)
        serial = one.end
        ready = start
        for j, block in enumerate(one.spans):
            span = tl.spans[4*i+j]
            assert (span["microbatch"], span["stage"]) == (i, j)
            begin = max(ready, free[j])
            free[j] = begin + block["end_us"] - block["start_us"]
            assert span["start_us"] == pytest.approx(begin, abs=tolerance)
            assert span["end_us"] == pytest.approx(free[j], abs=tolerance)
            ready = free[j] + f.hw.launch + 2*len(part)*f.shape.dim/(1000*f.hw.bandwidth)
        assert tl.completions[i][1] == pytest.approx(free[-1], abs=tolerance)
    assert tl.end == pytest.approx(free[-1], abs=tolerance)
    assert tl.end < serial
    diagonal = [tl.spans[i*4 + (3-i)] for i in range(4)]
    assert max(x["start_us"] for x in diagonal) < min(x["end_us"] for x in diagonal)
    assert tl.bytes == traffic
    assert dict(tl.busy) == pytest.approx(dict(busy))
    actual.finish(set())
    assert actual.kv.blocks == mem.kv.blocks
    assert actual.used == mem.used


def test_segment_and_completion(scale):
    name, ev = scale
    w = dict(model_variant=name, batch=5, prefill_len=3, decode_len=17)
    env = ServingEnv(variant="C9", environment=HARDWARE["system2_scale"], workloads=[w],
                     serving=dict(warm=True, batch=16, budget=512, chunk=2), evaluators={name:ev},
                     normalizations={}, reward_normalizations={workload_key(w):1.})
    env.reset()
    obs, _, _, _, _ = env.step([0]*9)
    assert env.counts["forwards"] == 2
    assert obs.shape == (10,) and env.action_space.shape == (9,)
    assert 0.25 < obs[0] <= 1 and obs[1] == 0
    assert env.scheduler.first["0"] == env.scheduler.first["1"] < env.scheduler.first["4"]
    done = False
    while not done:
        obs, _, done, _, info = env.step([1]*9)
        assert 0 <= obs[1] <= 1
    assert (info["prefill_decisions"], info["decode_decisions"]) == (1, 8)
    assert info["forwards"] == 18
    assert len(env.scheduler.results) == 5
    assert env.scheduler.results[-1]["finish_us"] == env.now
    assert not any(env.memory.kv.blocks)
    env.close()
