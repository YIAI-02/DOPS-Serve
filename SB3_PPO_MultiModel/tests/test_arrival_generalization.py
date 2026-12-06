"""到达分布、训练完成门禁、配对回放和真实三模型推理入口的验收。"""
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
import shutil

import numpy as np
import pytest

from dops_sb3 import arrival_generalization as gen
from dops_sb3.execution import model_shapes, workload_key


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def window(index=1, entries=((0.0, 77, 1), (0.4, 81, 3), (1.0, 77, 2))):
    return {"id": index, "requests": [{"source_row": i, "timestamp_us": i * 1000000,
        "arrival_s": t, "prefill_len": p, "decode_len": d} for i, (t, p, d) in enumerate(entries)]}


@pytest.fixture
def config():
    return gen.read_json(gen.ROOT / "configs/arrival_generalization.json")


@pytest.fixture
def completed(tmp_path):
    root = tmp_path / "training"
    spec = gen.read_json(gen.ROOT / "configs/multimodel432.json")
    environment = gen.read_json(gen.ROOT / "configs/environment.json")
    shapes = model_shapes(spec["train"])
    keys = [workload_key(w) for w in spec["train"]]
    launch = {"boya": {"training_array": 100}, "wm2": {"training_array": 200, "select_job": 300}}
    save(root / "launch.json", launch)
    jobs = {}
    for index, variant in enumerate("ABCD"):
        for seed in range(3):
            path = root / variant / f"seed{seed}"
            job_id = f"{100 if variant in 'AB' else 200}_{index * 3 + seed}"
            jobs[f"{variant}/seed{seed}"] = {"job_id": job_id, "state": "COMPLETED", "exit_code": "0:0"}
            summary = {"variant": variant, "seed": seed, "actual_timesteps": 1002240, "smoke": False,
                "final": {"normalized_latency": .2 if seed in (1, 2) else .4, "workloads": dict.fromkeys(keys, {})}}
            for name, value in (("summary", summary), ("workloads", spec), ("model_shapes", shapes),
                ("environment_config", environment), ("normalization", {}), ("ppo_config", {}), ("experiment", {})):
                save(path / f"{name}.json", value)
            (path / "last_model.zip").write_bytes(f"test fixture {variant}{seed}".encode())
    jobs["bifocal_select"] = {"job_id": "300", "state": "COMPLETED", "exit_code": "0:0"}
    save(root / "training_completion.json", {"training_root": str(root), "jobs": jobs})
    save(root / "bifocal/selected.json", {"params": {"reuse_window": 128},
        "scope": {"workloads": spec["train"], "model_shapes": shapes, "environment": environment},
        "workloads": dict.fromkeys(keys, {"verified_replay": True})})
    return root, root / "training_completion.json"


def test_final_training_scores_select_same_policy_across_models(completed):
    root, proof = completed
    selection, _ = gen.select_models(root, proof)
    assert {v: row["seed"] for v, row in selection["selected"].items()} == dict.fromkeys("ABCD", 1)
    assert len(selection["candidates"]) == 12


def test_ab_can_freeze_without_cd_but_requires_all_six_completed_seeds(completed, tmp_path, monkeypatch):
    root, proof = completed
    data = gen.read_json(proof)
    data["variants"] = list("AB")
    data["jobs"] = {key: row for key, row in data["jobs"].items() if key.startswith(("A/", "B/", "bifocal"))}
    save(proof, data)
    for variant in "CD":
        shutil.rmtree(root / variant)
    out = tmp_path / "ab_generalization"
    monkeypatch.setattr(gen, "sample_trace", lambda *args: {})
    gen.prepare(root, tmp_path / "azure", tmp_path / "burst", out,
                gen.ROOT / "configs/arrival_generalization.json", proof)
    selection = gen.read_json(out / "selection.json")
    assert selection["variants"] == list("AB")
    assert {v: row["seed"] for v, row in selection["selected"].items()} == {"A": 1, "B": 1}
    assert len(selection["candidates"]) == 6
    assert {p.name for p in (out / "models").iterdir()} == {"A", "B"}
    data["jobs"]["B/seed2"]["state"] = "RUNNING"
    save(proof, data)
    with pytest.raises(RuntimeError, match="B/seed2"):
        gen.select_models(root, proof)


def test_model_selection_uses_completed_recovery_job(completed):
    root, proof = completed
    launch = gen.read_json(root / "launch.json")
    launch["wm2"]["training_replacements"] = {"C/seed0": {"job_id": "400_6", "path": "C/seed0_recovered"}}
    save(root / "launch.json", launch)
    with pytest.raises(RuntimeError, match="C/seed0"):
        gen.select_models(root, proof)
    data = gen.read_json(proof)
    data["jobs"]["C/seed0"]["job_id"] = "400_6"
    save(proof, data)
    selection, _ = gen.select_models(root, proof)
    assert len(selection["candidates"]) == 12


@pytest.mark.parametrize("fault", ["running", "wrong_job", "failed_reload", "budget", "smoke", "shape", "bifocal"])
def test_gate_prevents_sampling_and_output_for_incomplete_training(completed, tmp_path, fault):
    root, proof = completed
    if fault in ("running", "wrong_job", "failed_reload"):
        data = gen.read_json(proof)
        data["jobs"]["D/seed2"].update({"running": {"state": "RUNNING"}, "wrong_job": {"job_id": "999"},
                                      "failed_reload": {"exit_code": "1:0"}}[fault])
        save(proof, data)
    elif fault in ("budget", "smoke"):
        path = root / "D/seed2/summary.json"
        summary = gen.read_json(path)
        summary.update({"budget": {"actual_timesteps": 999936}, "smoke": {"smoke": True}}[fault])
        save(path, summary)
    elif fault == "shape":
        save(root / "C/seed1/model_shapes.json", {})
    else:
        path = root / "bifocal/selected.json"
        selected = gen.read_json(path)
        next(iter(selected["workloads"].values()))["verified_replay"] = False
        save(path, selected)
    out = tmp_path / "generalization"
    with pytest.raises((RuntimeError, ValueError)):
        gen.prepare(root, tmp_path / "missing.csv", tmp_path / "missing.csv", out,
                    gen.ROOT / "configs/arrival_generalization.json", proof)
    assert not out.exists()


def test_freeze_precedes_any_test_sampling(completed, tmp_path, monkeypatch):
    root, proof = completed
    out = tmp_path / "generalization"
    seen = []
    def sample(source, dataset, config):
        assert (out / "models/A/model.zip").read_bytes() == b"test fixture A1"
        assert gen.read_json(out / "bifocal_params.json") == {"reuse_window": 128}
        assert gen.read_json(out / "training_completion.json") == gen.read_json(proof)
        seen.append(dataset)
        return {}
    monkeypatch.setattr(gen, "sample_trace", sample)
    gen.prepare(root, tmp_path / "azure", tmp_path / "burst", out,
                gen.ROOT / "configs/arrival_generalization.json", proof)
    assert seen == ["azure", "burstgpt"]
    with pytest.raises(FileExistsError):
        gen.prepare(root, tmp_path / "azure", tmp_path / "burst", out,
                    gen.ROOT / "configs/arrival_generalization.json", proof)


@pytest.mark.parametrize("dataset", ["azure", "burstgpt"])
def test_sampling_preserves_pairs_microseconds_and_disjoint_calibration(tmp_path, config, monkeypatch, dataset):
    config.update(windows=2, requests_per_window=4, calibration_requests=3)
    monkeypatch.setattr(gen.legacy, "USED_ROW_RANGES", ((8, 10),))
    source = tmp_path / "trace.csv"
    epoch = datetime(2024, 5, 10, tzinfo=timezone.utc)
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["TIMESTAMP", "ContextTokens", "GeneratedTokens"] if dataset == "azure"
                        else ["Timestamp", "Request tokens", "Response tokens"])
        for i in range(40):
            stamp = (epoch + timedelta(microseconds=i * 999937)).isoformat() if dataset == "azure" else i
            writer.writerow([stamp, 5000 if i == 2 else 100 + i, 1 + i])
    sampled = gen.sample_trace(source, dataset, config)
    assert sampled == gen.sample_trace(source, dataset, config)
    assert sampled["excluded"]["length_limit"] == 1
    assert sampled["source_duration_s"] == pytest.approx(39 * (.999937 if dataset == "azure" else 1))
    assert sampled["source_average_rps"] == pytest.approx(40 / sampled["source_duration_s"])
    rows = [r for w in [sampled["calibration"], *sampled["windows"]] for r in w["requests"]]
    assert len({r["source_row"] for r in rows}) == 11
    for w in [sampled["calibration"], *sampled["windows"]]:
        assert w["stratum_start"] <= w["eligible_start"] < w["stratum_end"]
        for r in w["requests"]:
            i = r["source_row"]
            assert (r["prefill_len"], r["decode_len"]) == (100 + i, 1 + i)
            expected = (i - w["requests"][0]["source_row"]) * (.999937 if dataset == "azure" else 1)
            assert r["arrival_s"] == pytest.approx(expected, abs=1e-12)
            if dataset == "burstgpt":
                assert i not in (8, 9, 10)


@pytest.mark.parametrize("cv", [.5, 1, 2, 4, 8])
def test_gamma_mean_cv_and_poisson_equivalence(cv):
    w = window(entries=[(0, 77, 2)] * 100000)
    generated = gen.synthetic_windows([w], rate=3, cv=cv, seed=31)
    intervals = np.diff([0, *[r["arrival_s"] for r in generated[0]["requests"]]])
    assert intervals.mean() == pytest.approx(1 / 3, rel=.08)
    assert intervals.std() / intervals.mean() == pytest.approx(cv, rel=.08)
    if cv == 1:
        np.testing.assert_array_equal(np.cumsum(np.random.default_rng(32).exponential(1 / 3, 100000)),
                                     [r["arrival_s"] for r in generated[0]["requests"]])
    assert {(r["prefill_len"], r["decode_len"]) for r in generated[0]["requests"]} == {(77, 2)}


def test_half_open_fractional_windows_overflow_and_context_limit(config):
    config.update(max_batch=2, max_context_len=12)
    w = window(entries=((0, 8, 2), (.1, 2, 8), (.9, 2, 8), (.999, 2, 8), (1, 2, 1)))
    batches = gen.make_batches([w], "14b", config)
    assert [b["workload"]["batch"] for b in batches] == [1, 2, 1, 1]
    assert [b["ready_s"] for b in batches] == [1, 1, 1, 2]
    assert all(b["workload"]["model_variant"] == "14b" for b in batches)
    assert gen.scale_windows([w], 2)[0]["requests"][-1]["arrival_s"] == .5


def test_fifo_overload_short_requests_tpot_and_optional_slo(config):
    batches = gen.make_batches([window()], "7b", config)
    profiles = {workload_key(b["workload"]): {"0": .5, "1": 1, "2": 2, "3": 5} for b in batches}
    requests, services = gen.legacy.service_rows(batches, profiles, "pd", "test")
    assert [b["start_s"] for b in services] == [1, 6]
    assert [r["finish_s"] for r in requests] == [2, 6, 8]
    assert requests[-1]["queue_wait_s"] == 5
    result = gen.request_metrics(requests, services, services, None)
    assert result["online_duration_s"] == 8
    assert result["tpot_s_p50"] == pytest.approx(1.5)
    assert result["tpot_requests"] == 2
    assert result["goodput_requests_per_s"] is None
    result = gen.request_metrics(requests, services, services, {"ttft_s": 3, "tpot_s": 2})
    assert result["slo_attainment"] == pytest.approx(2 / 3)
    assert result["goodput_requests_per_s"] == .25


@pytest.mark.parametrize("variants", ["ABCD", "AB"])
def test_build_and_paired_report_across_all_three_models(tmp_path, config, variants):
    config.update(load_factors=[.5], gamma_cvs=[1, 4], windows=2, requests_per_window=3)
    save(tmp_path / "config.json", config)
    save(tmp_path / "selection.json", {"selected": dict.fromkeys(variants, {})})
    for dataset in ("azure", "burstgpt"):
        save(tmp_path / f"{dataset}_sample.json", {"windows": [window(1), window(2)]})
    save(tmp_path / "capacity.json", {"references": {f"{d}_{m}": {"capacity_rps": 1}
        for d in ("azure", "burstgpt") for m in config["models"]}})
    gen.build(tmp_path)
    cases = gen.read_json(tmp_path / "cases.json")
    assert len(cases) == 3 * 7
    for model in config["models"]:
        assert gen.read_json(tmp_path / "cases" / f"{model}_poisson_cv1_load0.5.json") == gen.read_json(
            tmp_path / "cases" / f"{model}_gamma_cv1_load0.5.json")
    methods = [method for method in gen.METHODS if method not in "ABCD" or method in variants]
    for method in methods:
        for shape in gen.read_json(tmp_path / "shapes.json"):
            save(tmp_path / "profiles" / method / f"{shape['key']}.json", {"workload": shape["workload"],
                "prefix_seconds": {str(n): (n + 1) * (2 if method == "pd" else 1) for n in shape["prefixes"]}})
    gen.aggregate(tmp_path)
    with (tmp_path / "report/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 21 * (4 + len(variants))
    assert {r["method"] for r in rows} == set(methods)
    assert {r["family"] for r in rows} == {"azure", "burstgpt", "poisson", "gamma"}
    assert all(float(r["service_reduction_vs_pd"]) == (0 if r["method"] == "pd" else .5) for r in rows)
    assert all(int(r["requests"]) == 6 for r in rows)


@pytest.fixture(scope="module")
def native_context(tmp_path_factory):
    import torch
    from stable_baselines3 import PPO
    from dops_sb3.env import PlacementEnv
    torch.set_num_threads(1)
    workloads = [{"model_variant": m, "prefill_len": 77, "batch": 2, "decode_len": 3}
                 for m in ("1.8b", "7b", "14b")]
    directory = tmp_path_factory.mktemp("arrival_native")
    env = PlacementEnv(variant="C", workloads=workloads, max_refresh_interval=256)
    normalizations = env.normalizations
    for variant in "ABCD":
        current = PlacementEnv(variant=variant, workloads=workloads, evaluators=env.evaluators,
                               normalizations=normalizations, max_refresh_interval=256)
        PPO("MlpPolicy", current, n_steps=2, batch_size=2, device="cpu", seed=0).save(directory / variant)
        current.close()
    env.close()
    return directory, workloads, normalizations


@pytest.mark.parametrize("method", gen.METHODS)
def test_native_profiles_load_policy_and_use_correct_model(native_context, method):
    directory, workloads, normalizations = native_context
    plans = directory / "plans"
    plans.mkdir(exist_ok=True)
    params = gen.read_json(gen.ROOT / "configs/bifocal_far.json")
    gen._init_profile(method, directory / f"{method}.zip" if method in "ABCD" else None, params, 256, plans)
    ends = []
    for w in workloads:
        key, curve = gen._profile((w, [0, 1, 2, 3], normalizations[workload_key(w)]))
        assert key.startswith(f"qwen_{w['model_variant']}_")
        assert 0 < curve["0"] < curve["1"] < curve["2"] < curve["3"]
        ends.append(curve["3"])
        if method == "all_npu":
            assert curve["3"] == pytest.approx(normalizations[key])
        if method == "bifocal":
            with gzip.open(plans / f"{key}.json.gz", "rt") as stream:
                saved = json.load(stream)
            assert saved["replayed_total_ms"] == pytest.approx(curve["3"] * 1000)
            assert saved["refresh_interval"] == 1
            assert saved["reserved_decode_tokens"] == 3
            assert saved["score_decode_budget"] == 4096
    assert len(set(ends)) == 3


def test_worker_pool_profile_cache_and_configuration_freeze(native_context, tmp_path):
    _, workloads, _ = native_context
    shapes = [{"key": workload_key(w), "workload": w, "prefixes": [0, 1, 2, 3]} for w in workloads]
    save(tmp_path / "environment_config.json", gen.read_json(gen.ROOT / "configs/environment.json"))
    save(tmp_path / "model_shapes.json", model_shapes(workloads))
    save(tmp_path / "selection.json", {"max_refresh_interval": 256, "reserved_decode_tokens": 4096})
    save(tmp_path / "bifocal_params.json", {})
    gen.profile_shapes(tmp_path, "pd", shapes, workers=1)
    before = [(p, p.stat().st_mtime_ns) for p in (tmp_path / "profiles/pd").glob("qwen_*.json")]
    gen.profile_shapes(tmp_path, "pd", shapes, workers=1)
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in before)
    assert len(before) == 3
    save(tmp_path / "model_shapes.json", {})
    with pytest.raises(ValueError, match="模型结构"):
        gen.profile_shapes(tmp_path, "pd", shapes, workers=1)


def test_original_reference_reuses_legacy_kv_inputs_and_pd(tmp_path, config, monkeypatch):
    source, out = tmp_path / 'frozen', tmp_path / 'reference'
    for name, value in (('config.json', config), ('selection.json', {'max_refresh_interval': 256}),
                        ('environment_config.json', gen.read_json(gen.ROOT / 'configs/environment.json')),
                        ('model_shapes.json', model_shapes([{'model_variant': m} for m in config['models']]))):
        save(source / name, value)
    for dataset in ('azure', 'burstgpt'):
        save(source / f'{dataset}_sample.json', {'windows': [window()]})
    save(source / 'capacity.json', {'references': {f'{d}_{m}': {'capacity_rps': 1}
        for d in ('azure', 'burstgpt') for m in config['models']}})
    gen.build(source)
    assert len(gen.read_json(source / 'cases.json')) == 174
    shapes = gen.read_json(source / 'shapes.json')
    for shape in shapes:
        save(source / 'profiles/pd' / f"{shape['key']}.json", {'workload': shape['workload'],
            'prefix_seconds': {str(n): 2 * (n + 1) for n in shape['prefixes']}})
    def no_selection(*args):
        raise AssertionError('Bifocal-only must not select PPO')
    monkeypatch.setattr(gen, 'select_models', no_selection)
    params = gen.ROOT / 'configs/bifocal_reference.json'
    gen.prepare_reference(source, out, params, gen.ROOT / 'configs/arrival_generalization.json')
    for path in source.rglob('*'):
        if path.is_file() and path.name != 'selection.json' and 'profiles' not in path.parts:
            assert (out / path.relative_to(source)).read_bytes() == path.read_bytes()
    assert (out / 'profiles/pd').exists()
    assert gen.read_json(out / 'selection.json')['reserved_decode_tokens'] is None
    assert gen.read_json(out / 'selection.json')['score_decode_budget'] == 4096
    assert not (out / 'models').exists()
    assert (out / 'bifocal_params.json').read_bytes() == params.read_bytes()
    for shape in shapes:
        save(out / 'profiles/pd' / f"{shape['key']}.json", {'workload': shape['workload'],
            'prefix_seconds': {str(n): 2 * (n + 1) for n in shape['prefixes']}})
        save(out / 'profiles/bifocal' / f"{shape['key']}.json", {'workload': shape['workload'],
            'prefix_seconds': {str(n): n + 1 for n in shape['prefixes']}})
    gen.aggregate(out)
    summary = gen.read_json(out / 'report/summary.json')
    assert summary['methods'] == ['pd', 'bifocal'] and summary['cases'] == 174
    assert len(summary['metrics']) == 348
    assert all(r['service_reduction_vs_pd'] == (0 if r['method'] == 'pd' else .5)
               for r in summary['metrics'])
