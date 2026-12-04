"""Final 按 seed 汇总；模型先等权，标准差只跨 seed 计算。"""
import pytest

from dops_sb3.mixed_results import final_model_statistics


def test_final_report_keeps_all_seeds_and_equal_model_weight():
    rows = []
    for seed in range(3):
        for model, ratio, count in (("1.8b", .2, 1), ("7b", .5, 2), ("14b", .8, 3)):
            for _ in range(count):
                rows.append({"variant": "A", "seed": seed, "stage": "final", "model_variant": model,
                             "ratio_to_pd": ratio + seed * .1, "normalized_latency": ratio + seed * .1,
                             "latency_ms": (ratio + seed * .1) * 100})
    rows.append({"variant": "A", "seed": 0, "stage": "best", "model_variant": "1.8b",
                 "ratio_to_pd": 0, "normalized_latency": 0, "latency_ms": 0})
    seeds, statistics = final_model_statistics(rows)
    assert len(seeds) == 12
    assert {r["seed"] for r in seeds} == {0, 1, 2}
    overall = next(row for row in statistics if row["model_variant"] == "all")
    assert overall["n_seeds"] == 3
    assert overall["ratio_to_pd_mean"] == pytest.approx(.6)
    assert overall["ratio_to_pd_std"] == pytest.approx(.1)
    small = next(row for row in statistics if row["model_variant"] == "1.8b")
    assert small["ratio_to_pd_mean"] == pytest.approx(.3)
    assert small["ratio_to_pd_std"] == pytest.approx(.1)
