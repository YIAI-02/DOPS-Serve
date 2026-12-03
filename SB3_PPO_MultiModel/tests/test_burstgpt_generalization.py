import csv
import json
import os
from pathlib import Path
import subprocess

import pytest

from dops_sb3 import burstgpt_generalization as gen


def make_window(index, entries):
    return {"id": index, "requests": [
        {"source_row": index * 1000 + i, "timestamp_s": 100 + arrival,
         "arrival_s": arrival, "prefill_len": prompt, "decode_len": decode}
        for i, (arrival, prompt, decode) in enumerate(entries)]}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_sampling_keeps_pairs_gaps_and_new_rows(tmp_path):
    source = tmp_path / "trace.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Timestamp", "Request tokens", "Response tokens"])
        writer.writerows((i * 10, 9000 if i == 3 else 100 + i, 1 + i) for i in range(40))
    first = gen.select_windows(source, count=4, size=3, seed=21, excluded_ranges=((10, 12),))
    assert first == gen.select_windows(source, count=4, size=3, seed=21, excluded_ranges=((10, 12),))
    assert first["source_records"] == 40 and first["excluded_input_over_8192"] == 1
    seen = []
    for window in first["windows"]:
        block = window["requests"]
        assert len(block) == 3
        assert window["stratum_start"] <= window["eligible_start"]
        assert window["eligible_start"] + 3 <= window["stratum_end"]
        for row in block:
            index = row["source_row"]
            assert index not in (3, 10, 11, 12)
            assert (row["prefill_len"], row["decode_len"]) == (100 + index, 1 + index)
            assert row["arrival_s"] == 10 * (index - block[0]["source_row"])
            seen.append(index)
    assert len(set(seen)) == 12


def test_window_boundaries_overflow_and_rate_regrouping():
    window = make_window(0, [(0, 100, 3)] * 33 + [(1, 700, 1), (10, 100, 2), (10, 100, 2)])
    original = gen.make_batches([window], 1)
    assert [b["workload"]["batch"] for b in original] == [16, 16, 1, 1, 2]
    assert [b["ready_s"] for b in original] == [1, 1, 1, 2, 11]
    fast = gen.make_batches([window], 10)
    assert [b["workload"]["batch"] for b in fast] == [16, 16, 2, 2]
    assert [b["ready_s"] for b in fast] == [1, 1, 1, 2]
    mixed = fast[2]
    assert mixed["workload"] == {"prefill_len": 700, "batch": 2, "decode_len": 3}
    faster = gen.make_batches([window], 20)
    assert [b["workload"]["batch"] for b in faster] == [16, 16, 4]
    assert [b["ready_s"] for b in faster] == [1, 1, 1]
    assert [r["source_row"] for b in faster for r in b["requests"]] == list(range(36))
    assert gen.make_batches([window], 50)[-1]["requests"][-1]["arrival_s"] == 0.2


def test_replay_counts_window_wait_queue_and_short_request_completion():
    windows = [make_window(0, [(0, 100, 1), (4, 200, 3), (10, 100, 2)]),
               make_window(1, [(0, 100, 2)])]
    batches = gen.make_batches(windows, 10)
    profiles = {"p200_b2_d3": {"0": 0.5, "1": 1.0, "3": 5.0},
                "p100_b1_d2": {"0": 0.5, "1": 1.0, "2": 2.0}}
    requests, services = gen.service_rows(batches, profiles, "A", 10)
    assert [b["start_s"] for b in services] == [1, 6, 1]
    assert [b["finish_s"] for b in services] == [6, 8, 3]
    assert [r["finish_s"] for r in requests] == [2, 6, 8, 3]
    assert [r["batch_wait_s"] for r in requests] == pytest.approx([1, 0.6, 1, 1])
    assert requests[2]["device_wait_s"] == 4
    assert requests[2]["queue_wait_s"] == 5
    assert requests[2]["ttft_s"] == 6 and requests[2]["e2e_s"] == 7
    result = gen.metrics(requests, services, services)
    assert result["online_duration_s"] == 11
    assert result["actual_output_tokens"] == 8
    assert result["output_tokens_per_s"] == pytest.approx(8 / 11)
    assert result["service_total_s"] == 9
    assert result["service_reduction_vs_pd"] == 0


def test_main_metric_is_weighted_total_with_repeated_shapes():
    services = [{"window": 0, "batch_index": i, "service_s": value,
                 "prefill_s": value / 4, "decode_s": value * 3 / 4}
                for i, value in enumerate([10, 2, 2])]
    pd = [{**row, "service_s": value} for row, value in zip(services, [20, 10, 10])]
    result = gen.placement_metrics(services, pd)
    assert result["service_total_s"] == 14 and result["pd_service_total_s"] == 40
    assert result["service_reduction_vs_pd"] == pytest.approx(0.65)
    assert result["service_reduction_vs_pd"] != pytest.approx((0.5 + 0.8 + 0.8) / 3)


def make_training_tree(root):
    winners = {"A": 1, "B": 2, "C": 0, "D": 1}
    environment = gen.read_json(gen.ROOT / "configs/environment.json")
    for variant in "ABCD":
        for seed in range(3):
            path = root / "env64" / variant / f"seed{seed}"
            score = 0.2 if seed == winners[variant] or (variant == "D" and seed == 2) else 0.4
            summary = {"variant": variant, "seed": seed, "smoke": False,
                       "actual_timesteps": gen.TARGET_STEPS[variant],
                       "final": {"normalized_latency": score, "workloads": {str(i): {} for i in range(196)}}}
            save(path / "summary.json", summary)
            save(path / "experiment.json", {"requested_timesteps": gen.TARGET_STEPS[variant]})
            save(path / "workloads.json", {"max_refresh_interval": 256})
            save(path / "environment_config.json", environment)
            for name in ("normalization", "ppo_config"):
                save(path / f"{name}.json", {})
            (path / "last_model.zip").write_bytes(f"{variant}{seed}".encode())
    return winners


def test_each_variant_selects_own_seed_and_breaks_ties_without_test_scores(tmp_path):
    winners = make_training_tree(tmp_path)
    selection = gen.select_models(tmp_path)
    assert {variant: row["seed"] for variant, row in selection["selected"].items()} == winners
    assert len(selection["candidates"]) == 12


@pytest.mark.parametrize("pending", ["missing", "old_budget"])
def test_prepare_blocks_before_sampling_or_creating_output_if_any_cd_incomplete(tmp_path, pending):
    make_training_tree(tmp_path)
    path = tmp_path / "env64/D/seed2/summary.json"
    if pending == "missing":
        path.unlink()
    else:
        summary = gen.read_json(path)
        summary["actual_timesteps"] = 414720
        save(path, summary)
    out = tmp_path / "new_run"
    with pytest.raises(RuntimeError, match="D/seed2"):
        gen.prepare(tmp_path, tmp_path / "no_trace.csv", tmp_path / "no_params.json", out)
    assert not out.exists()


def test_models_are_frozen_before_source_is_sampled(tmp_path, monkeypatch):
    make_training_tree(tmp_path)
    params, out = tmp_path / "params.json", tmp_path / "new_run"
    save(params, {"reuse_window": 512})

    class StopBeforeSampling(Exception):
        pass

    def inspect(source):
        assert set(gen.read_json(out / "selection.json")["selected"]) == set("ABCD")
        assert (out / "models/B/model.zip").read_bytes() == b"B2"
        assert gen.read_json(out / "bifocal_params.json") == {"reuse_window": 512}
        raise StopBeforeSampling()

    monkeypatch.setattr(gen, "select_windows", inspect)
    with pytest.raises(StopBeforeSampling):
        gen.prepare(tmp_path, tmp_path / "trace.csv", params, out)


def test_bifocal_refreshes_each_shape_and_preserves_generated_plans(tmp_path, monkeypatch):
    from dops_sb3 import bifocal_search
    original_stride = bifocal_search.REFRESH_TOKENS
    params = {"reuse_window": 512, "prefill_reuse_window": 64}
    monkeypatch.setattr(gen, "method_name", "bifocal", raising=False)
    monkeypatch.setattr(gen, "bifocal_params", params, raising=False)
    monkeypatch.setattr(gen, "plans_directory", tmp_path, raising=False)
    seen = []

    def trial(actual_params, seed, save_plans, **kwargs):
        decode = kwargs["decode_length"]
        seen.append((decode, kwargs["refresh_interval"]))
        assert kwargs["max_refresh_interval"] == 256
        assert actual_params == params and seed == 0 and save_plans and not kwargs["save_profiles"]
        return {"phases_ms": [100.0] * (decode + 1), "total_ms": 100 * (decode + 1),
                "plans": [{"step": 0, "plan": {"order": ["K", "Q"], "device_by_node": {"K": "PIM"}}}]}

    monkeypatch.setattr(bifocal_search, "run_trial", trial)
    monkeypatch.setattr(bifocal_search, "verify_replay", lambda result: result["total_ms"])
    for decode in (19, 8192, 1):
        w = {"prefill_len": 77, "batch": 3, "decode_len": decode}
        key, curve = gen._profile((w, [0, 1, decode], 1.0))
        saved = gen.read_json(tmp_path / f"{key}.json")
        assert saved["plans"][0]["plan"]["order"] == ["K", "Q"]
        assert curve["0"] == pytest.approx(0.1)
        assert curve[str(decode)] == pytest.approx((decode + 1) / 10)
    assert seen == [(19, 2), (8192, 256), (1, 1)]
    assert bifocal_search.REFRESH_TOKENS == original_stride


@pytest.mark.parametrize("variant", list("ABCD"))
def test_ppo_curve_uses_exact_shape_normalization_and_deterministic_actions(monkeypatch, variant):
    from dops_sb3 import env as env_module
    seen = []

    class FakeEnvironment:
        def __init__(self, evaluator, **kwargs):
            seen.append(kwargs)
            self.token_times = [0.2, 0.3, 0.5]

        def reset(self, options):
            return "observation", {}

        def step(self, action):
            assert action == "placement"
            return None, 0, True, False, {}

        def close(self):
            pass

    class FakePolicy:
        def predict(self, obs, deterministic):
            assert obs == "observation" and deterministic
            return "placement", None

    monkeypatch.setattr(env_module, "PlacementEnv", FakeEnvironment)
    for name, value in {"method_name": variant, "variant_name": variant,
                        "evaluator": object(), "policy": FakePolicy()}.items():
        monkeypatch.setattr(gen, name, value, raising=False)
    w = {"prefill_len": 77, "batch": 5, "decode_len": 2}
    key, curve = gen._profile((w, [0, 1, 2], 0.9))
    assert seen[0]["normalizations"] == {key: 0.9}
    assert seen[0]["workloads"] == [w] and seen[0]["variant"] == variant
    assert seen[0]["max_refresh_interval"] == 256
    assert curve == {"0": 0.2, "1": 0.3, "2": 0.5}


@pytest.mark.parametrize("method,expected", [("all_npu", [0, 0, 0]), ("all_pim", [1, 1, 1]), ("pd", [0, 1, 1])])
def test_fixed_baselines_use_correct_prefill_decode_placement(monkeypatch, method, expected):
    from dops_sb3 import env as env_module
    actions = []

    class FakeEnvironment:
        def __init__(self, evaluator, **kwargs):
            assert kwargs["variant"] == "C"
            self.phase = "prefill"
            self.token_times = [0.2, 0.3, 0.5]

        def reset(self, options):
            return None, {}

        def step(self, action):
            assert len(action) == 9 and all(action == action[0])
            actions.append(int(action[0]))
            self.phase = "decode"
            return None, 0, len(actions) == 3, False, {}

        def close(self):
            pass

    monkeypatch.setattr(env_module, "PlacementEnv", FakeEnvironment)
    for name, value in {"method_name": method, "variant_name": "C", "evaluator": object(), "policy": None}.items():
        monkeypatch.setattr(gen, name, value, raising=False)
    gen._profile(({"prefill_len": 77, "batch": 3, "decode_len": 2}, [0, 1, 2], 1.0))
    assert actions == expected


def test_slurm_entry_blocks_if_last_cd_reload_job_is_still_running(tmp_path):
    root, binaries = tmp_path / "training", tmp_path / "bin"
    root.mkdir()
    binaries.mkdir()
    (root / "submission.csv").write_text("extend100w_C,111\nextend100w_D,222\n")
    sacct = binaries / "sacct"
    sacct.write_text("#!/bin/sh\nprintf '%s\\n' '111_0|COMPLETED|' '111_1|COMPLETED|' '111_2|COMPLETED|' "
                     "'222_0|COMPLETED|' '222_1|COMPLETED|' '222_2|RUNNING|'\n")
    sacct.chmod(0o755)
    out = tmp_path / "new_run"
    result = subprocess.run(["bash", str(gen.ROOT / "slurm/burstgpt_generalization_hpc.sh"),
                             "prepare", str(root), str(out)], capture_output=True, text=True,
                            env={**os.environ, "SLURM_SUBMIT_DIR": str(tmp_path),
                                 "PATH": str(binaries) + os.pathsep + os.environ["PATH"]})
    assert result.returncode == 1
    assert "D/seed2 training and reload verification: RUNNING" in result.stderr
    assert not out.exists()


def test_artificial_end_to_end_report_has_32_paired_results(tmp_path):
    out, report = tmp_path / "run", tmp_path / "report"
    windows = [make_window(0, [(0, 100, 1), (1, 200, 3), (10, 100, 2)]),
               make_window(1, [(0, 100, 2), (1, 100, 1), (10, 100, 3)])]
    manifests = {rate: gen.make_batches(windows, rate) for rate in gen.RATES}
    shapes = gen.collect_shapes(manifests)
    save(out / "shapes.json", shapes)
    for rate, batches in manifests.items():
        save(out / f"batches_{rate}x.json", batches)
    for method in gen.METHODS:
        factor = 2 if method == "pd" else 1
        for shape in shapes:
            save(out / "profiles" / method / f"{shape['key']}.json",
                 {"workload": shape["workload"], "prefix_seconds": {str(n): factor * (n + 1) for n in shape["prefixes"]}})
    save(out / "selection.json", {"selected": {v: {"seed": 0, "actual_timesteps": gen.TARGET_STEPS[v],
         "normalized_latency": 0.2} for v in "ABCD"}})
    save(out / "sample_statistics.json", {})
    save(out / "bifocal_params.json", {})
    save(out / "windows.json", {"source_records": 100, "excluded_input_over_8192": 1,
         "seed": 20261120, "window_count": 2, "requests_per_window": 3})
    gen.aggregate(out, report)
    with (report / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    for row in rows:
        assert int(row["requests"]) == 6
        assert float(row["service_reduction_vs_pd"]) == (0 if row["method"] == "pd" else 0.5)
    with (report / "window_metrics.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 64
    assert (report / "figures/service_reduction.png").stat().st_size > 0
    assert "CPU" in (report / "README.md").read_text()
