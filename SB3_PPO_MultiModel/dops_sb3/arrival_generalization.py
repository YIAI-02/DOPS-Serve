"""冻结三模型策略后，配对测试 Azure、Poisson、Gamma 与 BurstGPT 到达负载。"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import groupby
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import shutil

import numpy as np

from . import burstgpt_generalization as legacy
from .execution import ROOT, ensure_new_output, make_evaluator, model_shapes, refresh_stride, workload_key
from .plot import write_csv
from .train import write_json


METHODS = legacy.METHODS
MODEL_FILES = ("experiment.json", "workloads.json", "model_shapes.json", "normalization.json",
               "environment_config.json", "ppo_config.json", "summary.json")
AZURE_URL = ("https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/"
             "AzureLLMInferenceTrace_code_1week.csv")


def read_json(path):
    return json.loads(Path(path).read_text())


def select_models(root, completion):
    """十二份训练及原生重载全部成功后，才按训练网格 Final 分数选模。"""
    proof = read_json(completion)
    # A/B 提前测试使用独立完成记录；默认仍等待全部十二份。
    variants = proof.get("variants", list("ABCD"))
    if proof["training_root"] != str(root.resolve()):
        raise ValueError("完成记录与本次训练目录不一致")
    launch = read_json(root / "launch.json")
    expected_jobs = {}
    for variant in variants:
        cluster = launch['boya' if variant in 'AB' else 'wm2']
        for seed in range(3):
            key = f"{variant}/seed{seed}"
            original = f"{cluster['training_array']}_{'ABCD'.index(variant) * 3 + seed}"
            expected_jobs[key] = cluster.get("training_replacements", {}).get(key, {}).get("job_id", original)
    expected_jobs["bifocal_select"] = str(launch["wm2"]["select_job"])
    for name, job_id in expected_jobs.items():
        row = proof["jobs"].get(name)
        if row is None or row["job_id"] != job_id or (row["state"], row["exit_code"]) != ("COMPLETED", "0:0"):
            raise RuntimeError(f"训练、重载或 Bifocal 选参尚未完成：{name}")
    spec = read_json(ROOT / "configs/multimodel432.json")
    environment = read_json(ROOT / "configs/environment.json")
    shapes = model_shapes(spec["train"])
    keys = {workload_key(w) for w in spec["train"]}
    selected, candidates = {}, []
    reward_baselines = set()
    for variant in variants:
        group = []
        for seed in range(3):
            path = root / variant / f"seed{seed}"
            summary = read_json(path / "summary.json")
            reward_baselines.add(summary.get("reward_baseline", "all_npu"))
            if (summary["smoke"] or summary["actual_timesteps"] < spec["training_timesteps"][variant]
                    or (summary["variant"], summary["seed"]) != (variant, seed)):
                raise RuntimeError(f"正式训练预算尚未完成：{variant}/seed{seed}")
            if (read_json(path / "workloads.json") != spec
                    or read_json(path / "environment_config.json") != environment
                    or read_json(path / "model_shapes.json") != shapes
                    or set(summary["final"]["workloads"]) != keys):
                raise ValueError(f"训练工况、模型或硬件不一致：{path}")
            if not (path / "last_model.zip").is_file():
                raise FileNotFoundError(path / "last_model.zip")
            score = summary["final"]["normalized_latency"]
            if not math.isfinite(score) or score <= 0:
                raise ValueError(f"Final 分数无效：{path}")
            group.append({"variant": variant, "seed": seed, "source": str(path.resolve()),
                          "actual_timesteps": summary["actual_timesteps"], "normalized_latency": score})
        candidates.extend(group)
        selected[variant] = min(group, key=lambda row: (row["normalized_latency"], row["seed"]))
    if len(reward_baselines) != 1:
        raise ValueError("Selected policies must use the same reward baseline")
    reward_reference = "PD" if reward_baselines == {"pd"} else "all_NPU"
    bifocal = read_json(root / "bifocal/selected.json")
    if (bifocal["scope"]["workloads"] != spec["train"]
            or bifocal["scope"]["model_shapes"] != shapes
            or bifocal["scope"]["environment"] != environment
            or set(bifocal["workloads"]) != keys
            or not all(row["verified_replay"] for row in bifocal["workloads"].values())):
        raise ValueError("Bifocal 的共同训练工况或回放验收不完整")
    return {"training_root": str(root.resolve()), "variants": variants, "candidates": candidates, "selected": selected,
            "rule": f"per-variant lowest Final mean T/T_{reward_reference} on 432 training workloads; lower seed breaks ties",
            "max_refresh_interval": spec["max_refresh_interval"]}, bifocal


def timestamp_us(text):
    """Azure 2024 发布的是带时区的微秒时间戳，避免先转大浮点秒再相减。"""
    instant = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    delta = instant - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds


def sample_trace(source, dataset, config):
    """保留原时间间隔和长度配对；只剔除不支持的记录，不裁剪 token 长度。"""
    rows, excluded = [], Counter()
    total = 0
    first_stamp, last_stamp = None, None
    with source.open(newline="", encoding="utf-8-sig") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            total += 1
            if dataset == "azure":
                stamp = timestamp_us(row["TIMESTAMP"])
                prompt, decode = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            else:
                stamp = int(row["Timestamp"]) * 1000000
                prompt, decode = int(row["Request tokens"]), int(row["Response tokens"])
            first_stamp = stamp if first_stamp is None else min(first_stamp, stamp)
            last_stamp = stamp if last_stamp is None else max(last_stamp, stamp)
            if prompt < 1 or decode < 1:
                excluded["nonpositive_length"] += 1
            elif prompt > config["max_prefill_len"] or decode > config["max_decode_len"]:
                excluded["length_limit"] += 1
            elif prompt + decode > config["max_context_len"]:
                excluded["context_limit"] += 1
            elif dataset == "burstgpt" and any(lo <= index <= hi for lo, hi in legacy.USED_ROW_RANGES):
                excluded["previously_used_rows"] += 1
            else:
                rows.append((stamp, index, prompt, decode))
    rows.sort()
    count = config["windows"] + 1
    rng, windows = random.Random(config["seed"]), []
    for section in range(count):
        size = config["calibration_requests"] if section == 0 else config["requests_per_window"]
        lo, hi = section * len(rows) // count, (section + 1) * len(rows) // count
        if hi - lo < size:
            raise ValueError(f"{dataset} 的第 {section} 层不足 {size} 条合格请求")
        start = rng.randrange(lo, hi - size + 1)
        block = rows[start:start + size]
        windows.append({"id": section, "stratum_start": lo, "stratum_end": hi, "eligible_start": start, "requests": [
            {"source_row": index, "timestamp_us": stamp, "arrival_s": (stamp - block[0][0]) / 1000000,
             "prefill_len": prompt, "decode_len": decode} for stamp, index, prompt, decode in block]})
    duration = (last_stamp - first_stamp) / 1000000
    return {"dataset": dataset, "source": str(source.resolve()), "source_bytes": source.stat().st_size,
            "source_records": total, "eligible_records": len(rows), "excluded": dict(excluded),
            "source_start_us": first_stamp, "source_end_us": last_stamp, "source_duration_s": duration,
            "source_average_rps": total / duration,
            "timestamp_resolution": "microseconds" if dataset == "azure" else "integer seconds",
            "calibration": windows[0], "windows": windows[1:]}


def synthetic_windows(windows, rate, cv, seed):
    """外生到达时间不依赖服务完成；Gamma 的 shape=1/CV²，scale=CV²/rate。"""
    if rate <= 0 or cv <= 0:
        raise ValueError("rate 和 CV 必须为正")
    result = []
    for window in windows:
        rng = np.random.default_rng(seed + window["id"])
        intervals = (rng.exponential(1 / rate, len(window["requests"])) if cv == 1
                     else rng.gamma(1 / cv**2, cv**2 / rate, len(window["requests"])))
        result.append({"id": window["id"], "requests": [
            {**r, "arrival_s": float(t)} for r, t in zip(window["requests"], np.cumsum(intervals))]})
    return result


def scale_windows(windows, factor):
    if factor <= 0:
        raise ValueError("时间缩放因子必须为正")
    return [{"id": window["id"], "requests": [{**r, "arrival_s": r["arrival_s"] / factor}
             for r in window["requests"]]} for window in windows]


def make_batches(windows, model, config):
    batches = []
    width = config["batch_window_s"]
    for window in windows:
        index = 0
        for bucket, requests in groupby(window["requests"], key=lambda r: math.floor(r["arrival_s"] / width)):
            # 半开时间窗在窗末就绪；组批由请求决定，所有放置方法使用同一清单。
            group = []
            for request in requests:
                proposed = group + [request]
                prompt = max(r["prefill_len"] for r in proposed)
                decode = max(r["decode_len"] for r in proposed)
                if group and (len(proposed) > config["max_batch"] or prompt + decode > config["max_context_len"]):
                    batches.append(_batch(window["id"], index, bucket, width, group, model))
                    index += 1
                    group = [request]
                else:
                    group = proposed
            batches.append(_batch(window["id"], index, bucket, width, group, model))
            index += 1
    return batches


def _batch(window, index, bucket, width, requests, model):
    return {"window": window, "batch_index": index, "bucket": bucket, "ready_s": (bucket + 1) * width,
            "requests": requests, "workload": {"model_variant": model, "batch": len(requests),
            "prefill_len": max(r["prefill_len"] for r in requests),
            "decode_len": max(r["decode_len"] for r in requests)}}


def arrival_statistics(windows):
    requests = [r for w in windows for r in w["requests"]]
    intervals = np.concatenate([np.diff([r["arrival_s"] for r in w["requests"]]) for w in windows])
    span = sum(w["requests"][-1]["arrival_s"] for w in windows)
    if span <= 0 or intervals.mean() <= 0:
        raise ValueError("采样片段没有正的到达间隔，无法定义平均 RPS 与 CV")
    peaks = [max(Counter(math.floor(r["arrival_s"]) for r in w["requests"]).values()) for w in windows]
    result = {"requests": len(requests), "arrival_span_s": span, "average_rps": len(requests) / span,
              "peak_1s_rps": max(peaks), "interarrival_cv": float(intervals.std() / intervals.mean())}
    for name, values in (("interarrival_s", intervals),
                         ("prefill_len", [r["prefill_len"] for r in requests]),
                         ("decode_len", [r["decode_len"] for r in requests])):
        result[name] = {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)}
    return result


def prepare(root, azure, burstgpt, out, config_path, completion):
    root, out = ensure_new_output(root), ensure_new_output(out)
    selection, bifocal = select_models(root, completion)
    config = read_json(config_path)
    selection["reserved_decode_tokens"] = None
    selection["score_decode_budget"] = 4096
    if set(config["models"]) != {"1.8b", "7b", "14b"}:
        raise ValueError("泛化测试必须覆盖本轮三个模型")
    # 先冻结训练网格选出的 Final，再读取测试源数据，禁止按测试分数重选 seed 或参数。
    out.mkdir(parents=True, exist_ok=False)
    for variant, chosen in selection["selected"].items():
        destination = out / "models" / variant
        destination.mkdir(parents=True)
        source = Path(chosen["source"])
        shutil.copy2(source / "last_model.zip", destination / "model.zip")
        for name in MODEL_FILES:
            shutil.copy2(source / name, destination / name)
    write_json(out / "selection.json", selection)
    write_json(out / "config.json", config)
    write_json(out / "bifocal_params.json", bifocal["params"])
    shutil.copy2(completion, out / "training_completion.json")
    shutil.copy2(ROOT / "configs/environment.json", out / "environment_config.json")
    write_json(out / "model_shapes.json", model_shapes([{"model_variant": m} for m in config["models"]]))
    for dataset, path in (("azure", azure), ("burstgpt", burstgpt)):
        write_json(out / f"{dataset}_sample.json", sample_trace(path, dataset, config))


def prepare_reference(source, out, params_path, config_path, *, reserved_decode_tokens=None):
    """复用冻结的到达清单与 PD 曲线，仅重新计算 Bifocal 参考。"""
    # 旧参考路径复用 PD；公开预算不同会改变 KV 容量，必须重新计算同预算 PD。
    source, out = ensure_new_output(source), ensure_new_output(out)
    config = read_json(config_path)
    if read_json(source / "config.json") != config:
        raise ValueError("参考来源与指定 arrival config 不一致")
    if read_json(source / "environment_config.json") != read_json(ROOT / "configs/environment.json"):
        raise ValueError("参考来源硬件配置不一致")
    shapes = read_json(source / "shapes.json")
    if reserved_decode_tokens is not None and reserved_decode_tokens < max(s["workload"]["decode_len"] for s in shapes):
        raise ValueError("公开输出预算不能小于冻结请求的实际输出长度")
    if read_json(source / "model_shapes.json") != model_shapes([s["workload"] for s in shapes]):
        raise ValueError("参考来源模型结构不一致")
    selection = read_json(source / "selection.json")
    cap = read_json(ROOT / "configs/multimodel432.json")["max_refresh_interval"]
    if selection["max_refresh_interval"] != cap:
        raise ValueError("参考来源刷新上限不一致")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "environment_config.json", "model_shapes.json", "shapes.json",
                 "cases.json", "capacity.json", "azure_sample.json", "burstgpt_sample.json"):
        shutil.copy2(source / name, out / name)
    shutil.copytree(source / "cases", out / "cases")
    if selection.get("reserved_decode_tokens") == reserved_decode_tokens:
        legacy.load_profiles(source, "pd", shapes)
        shutil.copytree(source / "profiles/pd", out / "profiles/pd")
    shutil.copy2(params_path, out / "bifocal_params.json")
    write_json(out / "selection.json", {"selected": {}, "methods": ["pd", "bifocal"],
        "reference_source": str(source), "max_refresh_interval": cap,
        "reserved_decode_tokens": reserved_decode_tokens, "score_decode_budget": 4096,
        "reference_only": True, "params_source": str(params_path.resolve())})
    print(f"Bifocal reference prepared: {len(read_json(out / 'cases.json'))} cases, {len(shapes)} shapes", flush=True)


def _init_profile(method, model_path, params, cap, plans, reserved_decode_tokens=None):
    global _method, _policy, _params, _cap, _plans, _evaluators, _reserved_decode_tokens
    from stable_baselines3 import PPO
    _method, _params, _cap, _plans, _evaluators = method, params, cap, plans, {}
    _reserved_decode_tokens = reserved_decode_tokens
    _policy = PPO.load(model_path, device="cpu").policy if model_path is not None else None


def _profile(task):
    w, needed, denominator = task
    key, model = workload_key(w), w["model_variant"]
    if _method == "bifocal":
        from .bifocal_search import run_trial, verify_replay
        result = run_trial(_params, 0, save_plans=True, save_profiles=False, model_variant=model,
                           prompt_length=w["prefill_len"], batch=w["batch"], decode_length=w["decode_len"],
                           refresh_interval=refresh_stride(w["decode_len"], _cap),
                           reserved_decode_tokens=_reserved_decode_tokens, score_decode_budget=4096,
                           max_refresh_interval=_cap)
        result["replayed_total_ms"] = verify_replay(result)
        import gzip
        temporary = _plans / f"{key}.tmp"
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(result, handle)
        temporary.replace(_plans / f"{key}.json.gz")
        times = np.cumsum(result["phases_ms"]) / 1000
    else:
        from .env import PlacementEnv
        if model not in _evaluators:
            _evaluators[model] = make_evaluator(model)
        env = PlacementEnv(variant=_method if _policy is not None else "C", workloads=[w],
                           evaluators={model: _evaluators[model]}, normalizations={key: denominator},
                           max_refresh_interval=_cap, record_token_times=True,
                           reserved_decode_tokens=_reserved_decode_tokens)
        obs, _ = env.reset(options={"workload": w})
        done = False
        while not done:
            if _policy is None:
                action = np.full(9, int(_method == "all_pim" or (_method == "pd" and env.phase == "decode")))
            else:
                action, _ = _policy.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(action)
        times = np.asarray(env.token_times)
        env.close()
    if len(times) != w["decode_len"] + 1 or not np.isfinite(times).all() or times[0] <= 0 or (np.diff(times) < 0).any():
        raise ValueError(f"逐 token 服务曲线无效：{key}")
    return key, {str(n): float(times[n]) for n in needed}


def profile_shapes(out, method, shapes, workers, calibration=False):
    if read_json(out / "environment_config.json") != read_json(ROOT / "configs/environment.json"):
        raise ValueError("冻结后硬件配置已改变")
    if read_json(out / "model_shapes.json") != model_shapes([s["workload"] for s in shapes]):
        raise ValueError("冻结后模型结构已改变")
    base = out / "calibration" if calibration else out
    references = legacy.load_profiles(out, "all_npu", shapes) if method in "ABCD" else {}
    folder, plans = base / "profiles" / method, out / "bifocal_plans"
    folder.mkdir(parents=True, exist_ok=True)
    if method == "bifocal":
        plans.mkdir(exist_ok=True)
    remaining = [s for s in shapes if not (folder / f"{s['key']}.json").exists()]
    tasks = [(s["workload"], s["prefixes"], references[s["key"]][str(s["workload"]["decode_len"])]
              if method in "ABCD" else 1.0) for s in remaining]
    model = out / "models" / method / "model.zip" if method in "ABCD" else None
    selection = read_json(out / "selection.json")
    budget = selection["reserved_decode_tokens"]
    shape_by_key = {s["key"]: s["workload"] for s in shapes}
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
    with mp.get_context("forkserver").Pool(workers, initializer=_init_profile,
            initargs=(method, model, read_json(out / "bifocal_params.json"), selection["max_refresh_interval"], plans, budget)) as pool:
        for count, (key, times) in enumerate(pool.imap_unordered(_profile, tasks), len(shapes) - len(remaining) + 1):
            temporary = folder / f"{key}.tmp"
            write_json(temporary, {"workload": shape_by_key[key], "prefix_seconds": times})
            temporary.replace(folder / f"{key}.json")
            print(f"{method} {count}/{len(shapes)} {key}", flush=True)
    legacy.load_profiles(base, method, shapes)
    write_json(folder / "complete.json", {"method": method, "shapes": len(shapes),
                                          "completed_at": datetime.now(timezone.utc).isoformat()})


def calibrate(out, workers):
    config, entries = read_json(out / "config.json"), {}
    for dataset in ("azure", "burstgpt"):
        requests = read_json(out / f"{dataset}_sample.json")["calibration"]["requests"]
        for model in config["models"]:
            entries[f"{dataset}_{model}"] = [{"workload": {"model_variant": model, "batch": 1,
                "prefill_len": r["prefill_len"], "decode_len": r["decode_len"]}, "requests": [r]} for r in requests]
    shapes = legacy.collect_shapes(entries)
    profile_shapes(out, "pd", shapes, workers, calibration=True)
    profiles = legacy.load_profiles(out / "calibration", "pd", shapes)
    references = {}
    for name, batches in entries.items():
        total = sum(profiles[workload_key(b["workload"])][str(b["workload"]["decode_len"])] for b in batches)
        references[name] = {"requests": len(batches), "service_s": total, "capacity_rps": len(batches) / total}
    write_json(out / "capacity.json", {"definition": "C_ref: reciprocal mean cold PD batch=1 service time on separate calibration requests; not a measured maximum sustainable QPS",
                                       "references": references})


def build(out):
    config = read_json(out / "config.json")
    references = read_json(out / "capacity.json")["references"]
    cases, manifests = [], {}
    folder = out / "cases"
    folder.mkdir(exist_ok=False)
    for dataset in ("azure", "burstgpt"):
        windows = read_json(out / f"{dataset}_sample.json")["windows"]
        original = arrival_statistics(windows)
        for model in config["models"]:
            capacity = references[f"{dataset}_{model}"]["capacity_rps"]
            schedules = []
            if config["include_native_trace"]:
                schedules.append((f"{dataset}_native", {"family": dataset, "load_factor": None, "time_scale": 1.0}, windows))
            for load in config["load_factors"]:
                rate = load * capacity
                scale = rate / original["average_rps"]
                schedules.append((f"{dataset}_load{load:g}", {"family": dataset, "load_factor": load,
                    "time_scale": scale, "target_rps": rate}, scale_windows(windows, scale)))
                if dataset == "azure":
                    for family, cvs in (("poisson", (1.0,)), ("gamma", config["gamma_cvs"])):
                        for cv in cvs:
                            schedules.append((f"{family}_cv{cv:g}_load{load:g}", {"family": family,
                                "load_factor": load, "target_rps": rate, "target_cv": cv},
                                synthetic_windows(windows, rate, cv, config["seed"])))
            for name, fields, events in schedules:
                key = f"{model}_{name}"
                batches = make_batches(events, model, config)
                manifests[key] = batches
                case = {"id": key, "model_variant": model, "length_source": dataset, "capacity_rps": capacity,
                        **fields, "original_trace_statistics": original, "arrival_statistics": arrival_statistics(events),
                        "batch_counts": dict(Counter(b["workload"]["batch"] for b in batches)), "batches": len(batches)}
                write_json(folder / f"{key}.json", batches)
                cases.append(case)
    write_json(out / "cases.json", cases)
    write_json(out / "shapes.json", legacy.collect_shapes(manifests))


def request_metrics(requests, services, pd_services, slo):
    result = legacy.metrics(requests, services, pd_services)
    tpot = [(r["e2e_s"] - r["ttft_s"]) / (r["decode_len"] - 1) for r in requests if r["decode_len"] > 1]
    for name in ("batch_wait_s", "device_wait_s", "queue_wait_s", "ttft_s", "e2e_s"):
        result[f"{name}_p99"] = float(np.percentile([r[name] for r in requests], 99))
    for p in (50, 95, 99):
        result[f"tpot_s_p{p}"] = float(np.percentile(tpot, p)) if tpot else None
    result["tpot_requests"] = len(tpot)
    result["slo_attainment"] = result["goodput_requests_per_s"] = None
    if slo is not None:
        met = [r["ttft_s"] <= slo["ttft_s"] and (r["decode_len"] == 1 or
               (r["e2e_s"] - r["ttft_s"]) / (r["decode_len"] - 1) <= slo["tpot_s"]) for r in requests]
        result["slo_attainment"] = sum(met) / len(met)
        result["goodput_requests_per_s"] = sum(met) / result["online_duration_s"]
    return result


def aggregate(out):
    shapes, cases, config = (read_json(out / name) for name in ("shapes.json", "cases.json", "config.json"))
    selection = read_json(out / "selection.json")
    selected = selection["selected"]
    methods = selection.get("methods", [method for method in METHODS if method not in "ABCD" or method in selected])
    profiles = {method: legacy.load_profiles(out, method, shapes) for method in methods}
    report = out / "report"
    report.mkdir(exist_ok=True)
    summaries, window_rows = [], []
    for case in cases:
        batches = read_json(out / "cases" / f"{case['id']}.json")
        pd_services = legacy.service_rows(batches, profiles["pd"], "pd", case["id"])[1]
        for method in methods:
            requests, services = legacy.service_rows(batches, profiles[method], method, case["id"])
            common = {"case": case["id"], "model_variant": case["model_variant"], "family": case["family"],
                      "method": method, "load_factor": case.get("load_factor"), "target_cv": case.get("target_cv"),
                      "time_scale": case.get("time_scale"), "offered_rps": case["arrival_statistics"]["average_rps"]}
            summaries.append({**common, **request_metrics(requests, services, pd_services, config["slo"])})
            for window in sorted({b["window"] for b in services}):
                window_rows.append({**common, "window": window, **request_metrics(
                    [r for r in requests if r["window"] == window], [b for b in services if b["window"] == window],
                    [b for b in pd_services if b["window"] == window], config["slo"])})
            destination = out / "results" / case["id"] / method
            destination.mkdir(parents=True, exist_ok=True)
            for r in requests:
                r["tpot_s"] = (r["e2e_s"] - r["ttft_s"]) / (r["decode_len"] - 1) if r["decode_len"] > 1 else None
            write_csv(destination / "requests.csv", requests)
            write_csv(destination / "batches.csv", services)
    write_csv(report / "metrics.csv", summaries)
    write_csv(report / "window_metrics.csv", window_rows)
    write_json(report / "summary.json", {"completed_at": datetime.now(timezone.utc).isoformat(),
        "simulation_only": True, "cases": len(cases), "methods": methods, "metrics": summaries})
    lines = ["# 三模型到达负载泛化", "",
        "Azure 2024 与 BurstGPT 真实时间戳回放、Poisson 负载扫描、Gamma CV 扫描。三个模型分别运行，同一策略权重跨模型使用。",
        f"测试前按 432 个训练工况的 Final 分数为 {'/'.join(selected)} 各选一个 seed，Bifocal 使用训练网格已选参数。测试结果不参与选模或调参。",
        "", "固定时间窗组批，窗末就绪，FIFO 串行服务，所有方法共享请求与批次。到达时间不随完成时间推迟，包含过载后的排空时间。",
        "每批冷启动、按最大输入/输出补齐，短请求按 token 前缀曲线完成；策略仍只决定算子放置。结果不含算法 CPU 决策开销，不代表真机或连续组批服务。",
        "C_ref 来自单独校准片段的冷启动 PD、batch=1 平均服务耗时倒数；不是测得的最大可持续 QPS。真实轨迹同时报告原速与基于 C_ref 缩放的结果。",
        "Azure/Poisson/Gamma 共用相同的输入输出长度配对；Gamma 的 shape=1/CV²，scale=CV²/λ，CV=1 与 Poisson 共用同一到达序列。",
        "", "## 中间工件与结果", "",
        "- [逐场景、逐模型、逐方法指标](metrics.csv)与[逐片段指标](window_metrics.csv)。",
        "- 请求级 TTFT、E2E、TPOT、排队时间见 ../results；TPOT 对单 token 请求记为空，不计入 TPOT 分位数。",
        "- ../cases.json 保存原/缩放后平均与峰值 RPS、CV、P50/P95/P99 间隔、长度分位数和时间倍率。",
        "- ../azure_sample.json 与 ../burstgpt_sample.json 保存原行号、微秒时间、过滤计数和独立校准片段。",
        "- ../selection.json、../training_completion.json 保存选模与本轮所选策略的训练/重载完成证据；所有选择在测试前冻结。",
        "- ../bifocal_plans 保存新形状的原计划；每个计划生成后均独立逐 token 回放。",
        "", "未配置 SLO 时不虚构阈值：goodput 和 SLO attainment 留空；配置 ttft_s、tpot_s 后才计算，不作为性能通过标准。",
        "", "Azure 数据来源：" + AZURE_URL,
        "Azure 数据遵循 CC-BY；引用 Stojkovic et al., DynamoLLM, HPCA 2025。BurstGPT 来源：https://github.com/HPMLL/BurstGPT 。"]
    if (out / "training_control/summary.json").exists():
        lines[2:2] = ["[原训练范围内的对照](../training_control/README.md)：全部432训练工况的Initial/Final、PD/Bifocal及分配动作，单独统计。", ""]
    if selection.get("reference_only"):
        lines[2:4] = ["三个模型使用预先固定的 Bifocal 参数，仅做参考回放，不训练或选择 PPO。",
            f"请求、校准、场景、形状和 PD 曲线复用 {selection['reference_source']}；只重新生成 Bifocal 计划并独立逐 token 验证。"]
        lines = [line.replace("../selection.json、../training_completion.json 保存选模与本轮所选策略的训练/重载完成证据；所有选择在测试前冻结。",
                              "../selection.json 保存冻结输入和 PD 曲线的来源；../bifocal_params.json 保存本次固定参数。") for line in lines]
    (report / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    first = stages.add_parser("prepare")
    for name in ("root", "azure", "burstgpt", "out", "completion"):
        first.add_argument(name, type=Path)
    first.add_argument("--config", type=Path, default=ROOT / "configs/arrival_generalization.json")
    reference = stages.add_parser("prepare-reference")
    for name in ("source", "out", "params"):
        reference.add_argument(name, type=Path)
    reference.add_argument("--config", type=Path, default=ROOT / "configs/arrival_generalization.json")
    reference.add_argument("--reserved-decode-tokens", type=int)
    for stage in ("calibrate", "build", "profile", "report"):
        child = stages.add_parser(stage)
        child.add_argument("out", type=Path)
        if stage in ("calibrate", "profile"):
            child.add_argument("--workers", type=int, default=64)
        if stage == "profile":
            child.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.azure, args.burstgpt, args.out, args.config, args.completion)
    elif args.stage == "prepare-reference":
        prepare_reference(args.source, args.out, args.params, args.config,
                          reserved_decode_tokens=args.reserved_decode_tokens)
    elif args.stage == "calibrate":
        calibrate(args.out, args.workers)
    elif args.stage == "build":
        build(args.out)
    elif args.stage == "profile":
        profile_shapes(args.out, args.method, read_json(args.out / "shapes.json"), args.workers)
    else:
        aggregate(args.out)


if __name__ == "__main__":
    main()
