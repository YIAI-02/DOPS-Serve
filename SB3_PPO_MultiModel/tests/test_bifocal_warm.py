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


def test_rank_uses_only_three_fixed_warm_rounds(tmp_path, monkeypatch):
    from dops_sb3 import bifocal_warm_search as scan

    def fake(method, *args, fixed_plan, keep_plans, params, environment):
        assert environment == ENV
        assert args == (4, 128, 16, 3) and fixed_plan and keep_plans
        totals = [10, 30, 30, 30] if method == "PD" else [200, 18, 24, 21]
        for i, t in enumerate(totals):
            yield dict(round=i, plans=[{"step": 0}], resident_before_B={"PIM0": int(i > 0)},
                       resident_after_B={"PIM0": 1}, total_ms=t, prefill_ms=2, decode_ms=t - 2,
                       prefill_weight_B=int(i == 0), decode_weight_B=0)

    monkeypatch.setattr(scan, "batches", fake)
    records = {k: scan.measure(tmp_path, (4, 128, 16), k, params)
               for k, params in [("PD", None), ("X", scan.PARAMS)]}
    best = scan.rank(records)[0]
    assert best["name"] == "X" and best["cold_ms"] == 200
    assert best["warm_mean_ms"] == 21 and best["warm_weight_B"] == 0
    assert best["speedup_vs_PD"] == pytest.approx(30 / 21)
    assert best["reduction_vs_PD_pct"] == pytest.approx(30)


def test_fixed_scan_passes_the_candidate_to_the_original_scheduler(tmp_path):
    import gzip
    import json
    from dops_sb3.bifocal_search import run_trial
    from dops_sb3.bifocal_warm_search import PARAMS, measure

    params = dict(PARAMS, gamma=0, eta=0.7, amort_alpha=24)
    measure(tmp_path, (1, 16, 2), "X", params)
    with gzip.open(tmp_path / "X.json.gz", "rt") as f:
        saved = json.load(f)
    original = run_trial(params, 0, save_plans=True, prompt_length=16, batch=1,
                         decode_length=2, refresh_interval=4, environment=ENV)
    assert saved["plans"] == json.loads(json.dumps(original["plans"]))
    assert saved["rounds"][0]["phases_ms"] == pytest.approx(original["phases_ms"], rel=0, abs=1e-9)
    assert all(sum(r["loads_B"]) == 0 for r in saved["rounds"][1:])
