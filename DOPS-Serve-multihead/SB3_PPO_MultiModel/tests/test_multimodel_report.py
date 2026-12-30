"""用人工小表核对逐模型统计与共用参数选择，不作为训练性能证据。"""
import json
from pathlib import Path

import pytest

from dops_sb3.bifocal_multimodel import rank, result_path
from dops_sb3.execution import ROOT, model_shapes, workload_key
from dops_sb3.multimodel_report import report
from dops_sb3.train import write_json


def test_shared_parameter_selection_uses_normalized_equal_model_weight(tmp_path):
    workloads = [{"model_variant": m, "prefill_len": 64, "batch": 1, "decode_len": 4}
                 for m in ("1.8b", "7b", "14b")]
    baselines = {workload_key(w): {"all_npu": {"latency_s": scale}}
                 for w, scale in zip(workloads, (1, 10, 100))}
    scope = {"workloads": workloads, "candidates": {"balanced": {}, "large_model_only": {}},
             "max_refresh_interval": 256, "baselines": baselines}
    for shard in range(2):
        (tmp_path / f"part_{shard:03d}/results").mkdir(parents=True)
        write_json(tmp_path / f"part_{shard:03d}/spec.json", {"scope": scope, "shards": 2})
    for index, ratio in enumerate((.5, .5, .5, 1, 1, .1)):
        workload = workloads[index % 3]
        seconds = baselines[workload_key(workload)]["all_npu"]["latency_s"]
        write_json(result_path(tmp_path, index, 2), {"total_ms": seconds * ratio * 1000})
    _, ranking, values = rank(tmp_path)
    assert ranking[0]["candidate"] == "balanced"
    assert ranking[0]["normalized_latency"] == .5
    assert len(values) == 3
    result_path(tmp_path, 5, 2).unlink()
    with pytest.raises(FileNotFoundError):
        rank(tmp_path)


def test_report_keeps_each_model_and_each_seed(tmp_path):
    workloads = [{"model_variant": m, "prefill_len": 64, "batch": 1, "decode_len": 4}
                 for m in ("1.8b", "7b", "14b")]
    shapes = model_shapes(workloads)
    environment = json.loads((ROOT / "configs/environment.json").read_text())
    baselines = {workload_key(w): {"all_npu": {"latency_s": scale},
                                  "prefill_npu_decode_pim": {"latency_s": scale * .8}}
                 for w, scale in zip(workloads, (1, 10, 100))}
    scope = {"workloads": workloads, "model_shapes": shapes, "environment": environment, "baselines": baselines}
    (tmp_path / "bifocal").mkdir()
    write_json(tmp_path / "bifocal/selected.json", {
        "scope": scope, "candidate": "test_shared", "workloads": {
            workload_key(w): {"latency_s": baselines[workload_key(w)]["all_npu"]["latency_s"] * .6,
                              "verified_replay": True} for w in workloads}})
    for group, variant in enumerate("ABCD"):
        for seed in range(3):
            out = tmp_path / variant / f"seed{seed}"
            out.mkdir(parents=True)
            ratio = .2 + group * .1 + seed * .01
            write_json(out / "summary.json", {
                "variant": variant, "seed": seed, "actual_timesteps": 1002240, "smoke": False,
                "rollouts": 435, "complete_episodes": 30, "complete_requests": 30,
                "training_epochs": 4350, "optimizer_steps": 156600, "training_wall_s": 1,
                "model_episode_counts": dict.fromkeys(shapes, 10),
                "final": {"normalized_latency": ratio, "workloads": {
                    workload_key(w): {"latency_s": baselines[workload_key(w)]["all_npu"]["latency_s"] * ratio}
                    for w in workloads}}})
            write_json(out / "workloads.json", {"train": workloads, "heldout": [], "training_timesteps": dict.fromkeys("ABCD", 1002240)})
            for name, data in (("model_shapes", shapes), ("environment_config", environment), ("baselines", baselines),
                               ("normalization", {}), ("ppo_config", {})):
                write_json(out / f"{name}.json", data)
            (out / "last_model.zip").write_bytes(b"test fixture, not a trained policy")
    out = report(tmp_path)
    import csv
    with (out / "per_workload.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3 * (12 + 2)
    assert {row["model_variant"] for row in rows} == {"1.8b", "7b", "14b"}
    with (out / "by_model.csv").open() as handle:
        stats = list(csv.DictReader(handle))
    row = next(r for r in stats if r["model_variant"] == "all" and r["method"] == "A")
    assert float(row["mean_normalized_latency"]) == pytest.approx(.21)
    assert float(row["std_normalized_latency"]) == pytest.approx(.01)
    selection = json.loads((out / "selected_model/selection.json").read_text())
    assert selection["variant"] == "A" and selection["seed"] == 0
