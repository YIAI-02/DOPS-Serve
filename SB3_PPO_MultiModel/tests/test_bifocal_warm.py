"""独立逐步回放每一轮，复查批间只释放请求状态且不重复收取上一轮耗时。"""
import pytest

from dops_sb3.bifocal_warm import ENV, batches
from dops_sb3.execution import PrefixExecution, cold_snapshot, make_evaluator


@pytest.mark.parametrize("method", ["PD", "C78"])
def test_weight_only_warm_start(method):
    b, p, d = 1, 16, 2
    evaluator = make_evaluator(environment=ENV, workload=dict(batch=b, prefill_len=p, decode_len=d))
    snap = cold_snapshot(evaluator, p, b, d)
    results = list(batches(method, b, p, d, 1, keep_plans=True))
    cold, warm = results
    assert sum(cold["resident_before_B"].values()) == 0
    assert warm["resident_before_B"] == cold["resident_after_B"]
    assert cold["prefill_weight_B"] == 7_266_631_680
    if method == "PD":
        assert warm["prefill_weight_B"] == warm["decode_weight_B"] == 0
    for i, result in enumerate(results):
        if i:
            evaluator.release(snap, next(iter(snap.kv_reserved_tokens)))
            evaluator.reserve(snap, "new_request", p, d)
        assert list(snap.kv_written_tokens.values()) == [0]
        start = snap.now
        schedule = {x["step"]: x["plan"] for x in result["plans"]}
        for step in range(d + 1):
            if step in schedule:
                plan = schedule[step]
            before = snap.now
            replay = PrefixExecution(evaluator, snap, "decode" if step else "prefill", p)
            replay.order = tuple(plan["order"])
            replay.advance(plan["device_by_node"])
            assert replay.done
            assert result["phases_ms"][step] == pytest.approx((snap.now - before) * 1000, abs=1e-9, rel=0)
        assert list(snap.kv_written_tokens.values()) == [p + d]
        assert result["total_ms"] == pytest.approx((snap.now - start) * 1000, abs=1e-9, rel=0)


def test_fixed_plan_reuses_each_cold_segment(monkeypatch):
    from dops_sb3.bifocal_search import ContinuousBifocal

    runs = batches("C78", 1, 16, 5, 2, keep_plans=True, fixed_plan=True)
    cold = next(runs)
    assert [entry["step"] for entry in cold["plans"]] == [0, 1, 5]
    monkeypatch.setattr(ContinuousBifocal, "schedule", lambda *a, **kw: pytest.fail("热启动发生重排"))
    warm1, warm2 = runs
    assert cold["plans"] == warm1["plans"] == warm2["plans"]
    assert cold["resident_after_B"] == warm1["resident_before_B"] == warm2["resident_before_B"]
    assert warm1["loads_B"] == warm2["loads_B"] == [0] * 6
    assert warm1["phases_ms"] == pytest.approx(warm2["phases_ms"], rel=0, abs=1e-9)
