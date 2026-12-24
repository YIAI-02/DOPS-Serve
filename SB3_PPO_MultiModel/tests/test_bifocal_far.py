"""备份原版的数值回归、逐 token 独立回放与评分/KV 预算分离。旧 far 测试完整存入 preserved。"""
import json
import pytest
from dops_sb3.bifocal_search import run_trial, verify_replay
from dops_sb3.execution import ROOT

# 用简化前的计时器固定上下限及带宽利用率为 90%，启动为 5/10 µs，逐 token 回放核对。
EXPECTED = {'1.8b': 284.2184497483176, '7b': 633.7606700992033, '14b': 919.342139003504}

@pytest.mark.parametrize("model", EXPECTED)
def test_original_bifocal_fixed_timing(model):
    params = json.loads((ROOT / "configs/bifocal.json").read_text())
    result = run_trial(params, 0, save_plans=True, model_variant=model,
                       prompt_length=64, batch=1, decode_length=64, refresh_interval=4)
    assert result["total_ms"] == pytest.approx(EXPECTED[model], abs=1e-9, rel=0)
    assert verify_replay(result) == pytest.approx(result["total_ms"], abs=1e-9, rel=0)
    assert len(result["plans"]) == 17
    assert result["reserved_decode_tokens"] == result["score_decode_budget"] == 64


def test_arrival_keeps_actual_kv_and_separate_score_budget():
    params = json.loads((ROOT / "configs/bifocal.json").read_text())
    result = run_trial(params, 0, save_plans=True, model_variant="1.8b",
                       prompt_length=19, batch=1, decode_length=1,
                       refresh_interval=1, score_decode_budget=4096)
    assert result["reserved_decode_tokens"] == 1
    assert result["score_decode_budget"] == 4096
    assert verify_replay(result) == pytest.approx(result["total_ms"], abs=1e-9, rel=0)


def test_public_budget_far_configuration_cannot_silently_select_another_algorithm():
    params = json.loads((ROOT / "configs/bifocal.json").read_text())
    with pytest.raises(ValueError, match="恢复原版"):
        run_trial(dict(params, far_mode="both"), 0)
