"""固定批次有容量压力时，两个基线使用相同的准入边界。"""
import json

import pytest

from dops_sb3.bifocal_admission import admission_batches, admitted_rounds
from dops_sb3.bifocal_warm import batches
from dops_sb3.execution import HARDWARE, ROOT, make_evaluator


@pytest.mark.parametrize("model,sizes", [
    ("qwen3-4b", [5, 5, 5, 1]), ("qwen3-8b", [4, 4, 4, 4]), ("qwen3-14b", [4, 4, 4, 4])
])
def test_max_grid(model, sizes):
    first = make_evaluator(model, environment=HARDWARE["system1"])
    second = make_evaluator(model, environment=HARDWARE["system2"])
    assert admission_batches(first, 16, 4096, 4096) == sizes
    assert admission_batches(second, 16, 4096, 4096) == [16]


def test_lm_head_and_block_rounding():
    ev = make_evaluator("qwen3-8b", environment=HARDWARE["system1"])
    assert admission_batches(ev, 8, 4096, 1024) == [7, 1]
    assert admission_batches(ev, 8, 4096, 1023) == [7, 1]
    with pytest.raises(ValueError, match="单请求"):
        admission_batches(ev, 1, 4096, 65536)


def test_pd_without_split():
    env = ROOT / HARDWARE["system2"]
    case = (4, 128, 2)
    old = list(batches("PD", *case, 1, environment=env))
    new = list(admitted_rounds(env, case, warm_rounds=1))
    assert [r["total_ms"] for r in new] == [r["total_ms"] for r in old]
    assert new[1]["weight_B"] == 0


def test_split_preserves_weight_cache(tmp_path):
    env = tmp_path / "case.json"
    config = json.loads((ROOT / HARDWARE["system1"]).read_text())
    config["model_variant"] = "qwen3-4b"
    env.write_text(json.dumps(config))
    cold, warm = admitted_rounds(env, (16, 4096, 1), warm_rounds=1)
    assert cold["sizes"] == warm["sizes"] == [10, 6]
    assert 0 < warm["weight_B"] < cold["weight_B"]



def test_rank_first_decode_keeps_lookahead():
    from dops_sb3.bifocal_resident import propose
    params = dict(h=3, gamma=0.1, plan_hint_max=1, eta=0, amort_alpha=0, **{"lambda": 0})
    case = (1, 128, 1)
    ref, _ = propose(case, params, HARDWARE["system2"])
    plans, info = propose(case, dict(params, rank_first_decode=True), HARDWARE["system2"])
    assert plans[0] == ref[0]
    assert plans[1]["order"] != ref[1]["order"]
    assert info["score_calls"]["lookahead"] > 0
