"""前瞻网格必须保持对照独立，跨阶段使用真实的组合回放时间。"""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import sys

import pytest

from dops_sb3 import bifocal_phase_grid as grid


def source(tmp_path):
    root = tmp_path / "input"
    case = root / "b1_p16_d16"
    case.mkdir(parents=True)
    spec = dict(environment=json.loads((grid.ROOT / grid.ENV).read_text()),
                seed=0, resident=True, refresh_interval=4, warm_rounds=3,
                fixed_plan=True, cases=[[1, 16, 16]], params={})
    rows = []
    for name, ms, gamma in [("PD", 120, 0), ("R000", 100, 0), ("A", 110, .2), ("B", 105, .3)]:
        rows.append(dict(name=name, warm_mean_ms=ms, cold_ms=200))
        if name == "PD":
            continue
        knobs = dict(h=2, gamma=gamma)
        spec["params"][name] = knobs
        parts = [dict(step=i, plan=f"{name}{i}") for i in (0, 1, 5, 9, 13)]
        with gzip.open(case / f"{name}.json.gz", "wt") as f:
            json.dump(dict(params=knobs, plans=parts, score_calls=dict(lookahead=int(gamma > 0))), f)
    (root / "spec.json").write_text(json.dumps(spec))
    grid.write_rows(case / "ranking.csv", rows)
    return root


def test_positive_lookahead_only(tmp_path, monkeypatch):
    root = source(tmp_path)
    monkeypatch.setattr(sys, "argv", ["scan", "--sources", str(root), "--prefill", "R000",
                                     "--decode", "A", "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as stopped:
        grid.main()
    assert stopped.value.code == 2


def test_combinations_use_measured_time_and_exact_segment_sources(tmp_path, monkeypatch):
    root = source(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["scan", "--sources", str(root), "--prefill", "A", "B",
                                     "--decode", "B", "A", "--out", str(out)])
    monkeypatch.setattr(grid, "ProcessPoolExecutor", ThreadPoolExecutor)

    def replay(folder, case, name, params, *, fixed_plans, environment):
        assert json.loads(environment.read_text()) == json.loads((root / "spec.json").read_text())["environment"]
        p, d = name.split("__")
        assert p != d and case == (1, 16, 16)
        assert fixed_plans == {0: p + "0", 1: d + "1", 5: d + "5", 9: d + "9", 13: d + "13"}
        return dict(warm_mean_ms=90 if p == "A" else 140, cold_ms=400 if p == "A" else 100)

    monkeypatch.setattr(grid, "measure", replay)
    grid.main()
    with (out / "all.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["name"] for r in rows] == ["A__B", "B__B", "A__A", "B__A"]
    assert float(rows[0]["reduction_vs_R000_pct"]) == pytest.approx(10)
    assert float(rows[0]["reduction_vs_PD_pct"]) == pytest.approx(25)
