"""训练内对照的配对统计、冻结选择及原结果保留。"""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from dops_sb3.execution import workload_key
from dops_sb3.training_control import report


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def frozen(tmp_path, variants="AB"):
    root, out = tmp_path / "training", tmp_path / "arrival"
    workloads = [{"model_variant": model, "prefill_len": prompt, "batch": 1, "decode_len": 4}
                 for model in ("1.8b", "7b", "14b") for prompt in (64, 256)]
    scales = {workload_key(w): scale for w, scale in zip(workloads, (1, 10, 10, 100, 100, 1000))}
    baselines = {key: {name: {"latency_s": scale * ratio} for name, ratio in
                      (("all_npu", 1), ("all_pim", .9), ("prefill_npu_decode_pim", .8))}
                 for key, scale in scales.items()}
    save(root / "bifocal/selected.json", {"candidate": "fixed", "params": {"reuse_window": 128},
        "scope": {"workloads": workloads, "baselines": baselines, "environment": {}, "model_shapes": {}},
        "workloads": {key: {"latency_s": scale * .7, "verified_replay": True} for key, scale in scales.items()}})
    selection = {"training_root": str(root), "selected": {}, "candidates": []}
    for variant in variants:
        selected_seed = 1 if variant == "B" else 2
        for seed in range(3):
            source = root / variant / f"seed{seed}"
            initial, final = {}, {}
            for index, w in enumerate(workloads):
                key = workload_key(w)
                after = [0] * 9 + [1] * 9 if index % 2 == 0 else [1] * 9 + [0] + [1] * 8
                ratio = (.4 if index % 2 == 0 else .8) if seed == selected_seed else .1
                initial[key] = {"latency_s": scales[key] * 1.2, "actions": [0] * 18}
                final[key] = {"latency_s": scales[key] * ratio, "actions": after}
            save(source / "summary.json", {"variant": variant, "seed": seed,
                 "initial": {"workloads": initial}, "final": {"workloads": final}})
            save(source / "workloads.json", {"train": workloads})
            candidate = {"variant": variant, "seed": seed, "source": str(source)}
            selection["candidates"].append(candidate)
            if seed == selected_seed:
                selection["selected"][variant] = candidate
                shutil.copytree(source, out / "models" / variant)
                (out / "models" / variant / "model.zip").write_bytes(b"frozen model fixture")
    save(out / "selection.json", selection)
    for name, value in (("bifocal_params", {"reuse_window": 128}), ("environment_config", {}), ("model_shapes", {})):
        save(out / f"{name}.json", value)
    (out / "report").mkdir()
    (out / "report/metrics.csv").write_text("existing arrival results\n")
    return out


@pytest.mark.parametrize("variants", ["AB", "ABCD"])
def test_training_control_pairs_all_workloads_and_keeps_frozen_seed(tmp_path, variants):
    out = frozen(tmp_path, variants)
    original = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    target = report(out)
    rows = json.loads((target / "summary.json").read_text())["by_model"]
    selected = [r for r in rows if r["selected"] and r["model_variant"] == "1.8b"]
    assert {r["variant"] for r in selected} == set(variants)
    a = next(r for r in selected if r["variant"] == "A")
    assert a["seed"] == 2
    assert a["mean_change_vs_initial_pct"] == pytest.approx(-50)
    assert a["mean_change_vs_pd_pct"] == pytest.approx(-25)
    assert a["mean_change_vs_all_npu_pct"] == pytest.approx(-40)
    assert a["faster_than_bifocal_cases"] == 1
    assert a["changed_action_cases"] == 2 and a["distinct_final_plans"] == 2
    assert a["mean_changed_action_fraction"] == pytest.approx((9 + 17) / 36)
    assert a["same_as_pd_cases"] == 1 and a["same_as_all_npu_cases"] == 0
    with (target / "per_workload.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 6 * 3 * len(variants)
    with (target / "operator_placement.csv").open() as f:
        operators = list(csv.DictReader(f))
    q = next(r for r in operators if (r["variant"], r["model_variant"], r["phase"], r["operator"])
             == ("A", "1.8b", "decode", "Q"))
    assert float(q["initial_pim_fraction"]) == 0 and float(q["final_pim_fraction"]) == .5
    assert all(p.read_bytes() == data for p, data in original.items())
    with pytest.raises(FileExistsError):
        report(out)


def test_selected_control_uses_frozen_summary_instead_of_changed_training_copy(tmp_path):
    out = frozen(tmp_path)
    source = tmp_path / "training/A/seed2/summary.json"
    source.write_text("original path changed after freezing")
    target = report(out)
    rows = json.loads((target / "summary.json").read_text())["by_model"]
    a = next(r for r in rows if (r["variant"], r["seed"], r["model_variant"]) == ("A", 2, "1.8b"))
    assert a["mean_change_vs_initial_pct"] == pytest.approx(-50)


def test_training_control_rejects_missing_initial_case(tmp_path):
    out = frozen(tmp_path)
    path = out / "models/A/summary.json"
    data = json.loads(path.read_text())
    data["initial"]["workloads"].pop(next(iter(data["initial"]["workloads"])))
    save(path, data)
    with pytest.raises(ValueError, match="训练前后工况"):
        report(out)
    assert not (out / "training_control").exists()


@pytest.mark.parametrize("variants", ["AB", "ABCD"])
def test_compute_wrapper_adds_controls_after_freezing(tmp_path, variants):
    executable = tmp_path / "python"
    calls = tmp_path / "calls"
    executable.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\n')
    executable.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "slurm/arrival_generalization_boya.sh"
    subprocess.run(["bash", str(script), "prepare", "training", "arrival", variants], check=True,
                   env={**os.environ, "SLURM_SUBMIT_DIR": str(tmp_path), "PYTHON_BIN": str(executable), "CALLS": str(calls)})
    commands = calls.read_text().splitlines()
    assert commands[0].startswith("-u -m dops_sb3.arrival_generalization prepare ")
    assert commands[1] == "-m dops_sb3.training_control arrival"
    assert len(commands) == (3 if variants == "ABCD" else 2)
