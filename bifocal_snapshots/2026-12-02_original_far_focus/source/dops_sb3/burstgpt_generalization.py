"""冻结四组 Final 后，用真实到达事件生成固定时间窗批次并配对评估。"""
import argparse
from collections import Counter, defaultdict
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

from .execution import ROOT, make_evaluator, refresh_stride, workload_key
from .plot import write_csv
from .train import write_json


RATES = (1, 10, 20, 50)
METHODS = ("all_npu", "all_pim", "pd", "bifocal", "A", "B", "C", "D")
TARGET_STEPS = {"A": 1244160, "B": 1244160, "C": 1002240, "D": 1002240}
SAMPLE_SEED = 20261120
REFRESH_CAP = 256
# 只保留旧样本的原行号区间，避免重新抽到已见记录；旧长度、轨迹和结果均不复用。
USED_ROW_RANGES = ((441172, 441427), (448976, 449231), (675188, 675443),
                   (708206, 708461), (849375, 849630), (1058742, 1058997),
                   (1334152, 1334407), (1358835, 1359090))


def read_json(path):
    return json.loads(path.read_text())


def select_models(root):
    """所有 seed 达到目标后，分别按合成工况 Final 分数选优。"""
    candidates, selected = [], {}
    environment = read_json(ROOT / "configs/environment.json")
    for variant in "ABCD":
        group = []
        for seed in range(3):
            path = root / "env64" / variant / f"seed{seed}"
            summary_path = path / "summary.json"
            if not summary_path.exists():
                raise RuntimeError(f"Training is not complete: {variant}/seed{seed}")
            summary = read_json(summary_path)
            target = max(TARGET_STEPS[variant], read_json(path / "experiment.json")["requested_timesteps"])
            if summary["actual_timesteps"] < target or summary["smoke"]:
                raise RuntimeError(f"Training target not reached: {variant}/seed{seed}, target={target}")
            assert (summary["variant"], summary["seed"]) == (variant, seed)
            assert len(summary["final"]["workloads"]) == 196
            assert read_json(path / "environment_config.json") == environment
            assert read_json(path / "workloads.json")["max_refresh_interval"] == REFRESH_CAP
            assert (path / "last_model.zip").is_file()
            score = summary["final"]["normalized_latency"]
            assert math.isfinite(score) and score > 0
            group.append({"variant": variant, "seed": seed, "source": str(path.resolve()),
                          "actual_timesteps": summary["actual_timesteps"], "normalized_latency": score})
        candidates.extend(group)
        selected[variant] = min(group, key=lambda row: (row["normalized_latency"], row["seed"]))
    return {"rule": "lowest Final mean normalized latency on 196 synthetic workloads; ties use lower seed",
            "training_root": str(root.resolve()), "candidates": candidates, "selected": selected}


def select_windows(source, size=512, count=16, seed=SAMPLE_SEED, excluded_ranges=USED_ROW_RANGES):
    rows, total, excluded_length = [], 0, 0
    with source.open(newline="", encoding="utf-8-sig") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            total += 1
            timestamp = int(row["Timestamp"])
            prompt, decode = int(row["Request tokens"]), int(row["Response tokens"])
            if prompt > 8192:
                excluded_length += 1
            else:
                rows.append((timestamp, index, prompt, decode))
    rows.sort()
    # 分层后只选择连续合格记录；过滤不会压缩原时间间隔。
    blocked = [0]
    for _, index, _, _ in rows:
        blocked.append(blocked[-1] + any(lo <= index <= hi for lo, hi in excluded_ranges))
    rng, windows = random.Random(seed), []
    for section in range(count):
        lo, hi = section * len(rows) // count, (section + 1) * len(rows) // count
        starts = [start for start in range(lo, hi - size + 1)
                  if blocked[start + size] == blocked[start]]
        if not starts:
            raise ValueError(f"No eligible {size}-request block in section {section}")
        start = rng.choice(starts)
        block = rows[start:start + size]
        windows.append({"id": section, "stratum_start": lo, "stratum_end": hi,
                        "eligible_start": start, "requests": [
                            {"source_row": index, "timestamp_s": timestamp,
                             "arrival_s": timestamp - block[0][0], "prefill_len": prompt, "decode_len": decode}
                            for timestamp, index, prompt, decode in block]})
    return {"source": source.name, "timestamp_unit": "integer seconds", "seed": seed,
            "source_records": total, "excluded_input_over_8192": excluded_length,
            "length_eligible_records": len(rows), "excluded_used_row_ranges": excluded_ranges,
            "window_count": count, "requests_per_window": size, "windows": windows}


def make_batches(windows, rate, max_batch=16):
    batches = []
    for window in windows:
        index = 0
        # 原时间为整数秒；整数除法严格实现缩放后的半开区间 [k,k+1)。
        for bucket, requests in groupby(window["requests"], key=lambda r: r["arrival_s"] // rate):
            requests = list(requests)
            for start in range(0, len(requests), max_batch):
                group = [{**r, "arrival_s": r["arrival_s"] / rate}
                         for r in requests[start:start + max_batch]]
                shape = {"prefill_len": max(r["prefill_len"] for r in group), "batch": len(group),
                         "decode_len": max(r["decode_len"] for r in group)}
                batches.append({"window": window["id"], "batch_index": index, "bucket": bucket,
                                "ready_s": bucket + 1, "workload": shape, "requests": group})
                index += 1
    return batches


def collect_shapes(manifests):
    shapes, prefixes = {}, defaultdict(lambda: {0, 1})
    for batches in manifests.values():
        for batch in batches:
            w = batch["workload"]
            key = workload_key(w)
            shapes[key] = w
            prefixes[key].update(r["decode_len"] for r in batch["requests"])
    return [{"key": key, "workload": shapes[key], "prefixes": sorted(prefixes[key])}
            for key in sorted(shapes, key=lambda k: (-shapes[k]["decode_len"], k))]


def distribution(values):
    return {"min": int(min(values)), "max": int(max(values)),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}


def prepare(root, source, params, out):
    selection = select_models(root)
    # 新目录只创建一次，保证重跑计算时不能暗中重选模型或更换测试集。
    out.mkdir(parents=True, exist_ok=False)
    for variant, chosen in selection["selected"].items():
        destination = out / "models" / variant
        destination.mkdir(parents=True)
        source_model = Path(chosen["source"])
        shutil.copy2(source_model / "last_model.zip", destination / "model.zip")
        for name in ("experiment.json", "workloads.json", "normalization.json", "environment_config.json",
                     "ppo_config.json", "summary.json"):
            shutil.copy2(source_model / name, destination / name)
    write_json(out / "selection.json", selection)
    shutil.copy2(params, out / "bifocal_params.json")
    shutil.copy2(ROOT / "configs/environment.json", out / "environment_config.json")
    sample = select_windows(source)
    write_json(out / "windows.json", sample)
    manifests = {rate: make_batches(sample["windows"], rate) for rate in RATES}
    for rate, batches in manifests.items():
        write_json(out / f"batches_{rate}x.json", batches)
    shapes = collect_shapes(manifests)
    write_json(out / "shapes.json", shapes)
    requests = [r for window in sample["windows"] for r in window["requests"]]
    span = sum(window["requests"][-1]["arrival_s"] for window in sample["windows"])
    statistics = {"requests": len(requests), "unique_shapes": len(shapes),
                  "prefill_len": distribution([r["prefill_len"] for r in requests]),
                  "decode_len": distribution([r["decode_len"] for r in requests]),
                  "rates": {str(rate): {"batches": len(batches),
                            "batch_counts": dict(sorted(Counter(b["workload"]["batch"] for b in batches).items())),
                            "arrival_span_s": span / rate,
                            "requests_per_arrival_span_s": len(requests) * rate / span if span else None}
                            for rate, batches in manifests.items()}}
    write_json(out / "sample_statistics.json", statistics)
    print(json.dumps(statistics, ensure_ascii=False), flush=True)


def _init_profile(method, model_path, variant, params, plan_dir):
    global evaluator, policy, method_name, variant_name, bifocal_params, plans_directory
    from stable_baselines3 import PPO
    evaluator = make_evaluator() if method != "bifocal" else None
    policy = PPO.load(model_path, device="cpu").policy if model_path is not None else None
    method_name, variant_name = method, variant
    bifocal_params, plans_directory = params, plan_dir


def _profile(task):
    w, needed, denominator = task
    key = workload_key(w)
    if method_name == "bifocal":
        from . import bifocal_search
        # 每个 worker 的每个形状都刷新，不能继承模块默认的四 token 间隔。
        bifocal_search.REFRESH_TOKENS = refresh_stride(w["decode_len"], REFRESH_CAP)
        result = bifocal_search.run_trial(bifocal_params, 0, save_plans=True,
                    prompt_length=w["prefill_len"], batch=w["batch"], decode_length=w["decode_len"],
                    save_profiles=False)
        result["replayed_total_ms"] = bifocal_search.verify_replay(result)
        result["refresh_interval"] = bifocal_search.REFRESH_TOKENS
        write_json(plans_directory / f"{key}.json", result)
        times = np.cumsum(result["phases_ms"]) / 1000.0
    else:
        from .env import PlacementEnv
        env = PlacementEnv(evaluator, variant=variant_name, workloads=[w], normalizations={key: denominator},
                           max_refresh_interval=REFRESH_CAP, record_token_times=True)
        obs, _ = env.reset(options={"workload": w})
        done = False
        while not done:
            if policy is None:
                on_pim = method_name == "all_pim" or (method_name == "pd" and env.phase == "decode")
                action = np.full(9, int(on_pim))
            else:
                action, _ = policy.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(action)
        times = env.token_times
        env.close()
    assert len(times) == w["decode_len"] + 1
    assert np.isfinite(times).all() and times[0] > 0 and (np.diff(times) >= 0).all()
    return key, {str(n): float(times[n]) for n in needed}


def load_profiles(out, method, shapes):
    profiles = {}
    for shape in shapes:
        entry = read_json(out / "profiles" / method / f"{shape['key']}.json")
        assert entry["workload"] == shape["workload"]
        times = entry["prefix_seconds"]
        assert set(times) == {str(n) for n in shape["prefixes"]}
        values = [times[str(n)] for n in shape["prefixes"]]
        assert np.isfinite(values).all() and values[0] > 0 and (np.diff(values) >= 0).all()
        profiles[shape["key"]] = times
    return profiles


def profile_method(out, method, workers):
    assert read_json(out / "environment_config.json") == read_json(ROOT / "configs/environment.json")
    shapes = read_json(out / "shapes.json")
    references = load_profiles(out, "all_npu", shapes) if method != "all_npu" else {}
    folder = out / "profiles" / method
    folder.mkdir(parents=True, exist_ok=True)
    plan_dir = out / "bifocal_plans"
    if method == "bifocal":
        plan_dir.mkdir(exist_ok=True)
    remaining = [s for s in shapes if not (folder / f"{s['key']}.json").exists()]
    tasks = [(s["workload"], s["prefixes"], references[s["key"]][str(s["workload"]["decode_len"])]
              if method in "ABCD" else 1.0) for s in remaining]
    model = out / "models" / method / "model.zip" if method in "ABCD" else None
    params = read_json(out / "bifocal_params.json")
    shape_by_key = {s["key"]: s["workload"] for s in shapes}
    mp.set_forkserver_preload(["stable_baselines3", "dops_sb3.env"])
    with mp.get_context("forkserver").Pool(workers, initializer=_init_profile,
            initargs=(method, model, method if model is not None else "C", params, plan_dir)) as pool:
        for done, (key, times) in enumerate(pool.imap_unordered(_profile, tasks), len(shapes) - len(remaining) + 1):
            temporary = folder / f"{key}.tmp"
            write_json(temporary, {"workload": shape_by_key[key], "prefix_seconds": times})
            temporary.replace(folder / f"{key}.json")
            print(f"{method} {done}/{len(shapes)} {key}", flush=True)
    load_profiles(out, method, shapes)
    write_json(folder / "complete.json", {"method": method, "shapes": len(shapes),
                                          "completed_at": datetime.now(timezone.utc).isoformat()})


def service_rows(batches, profiles, method, rate):
    requests, services = [], []
    free = defaultdict(float)
    for batch in batches:
        w, window = batch["workload"], batch["window"]
        times = profiles[workload_key(w)]
        start = max(free[window], batch["ready_s"])
        service = times[str(w["decode_len"])]
        free[window] = start + service
        common = {"method": method, "rate": rate, "window": window, "batch_index": batch["batch_index"],
                  "bucket": batch["bucket"], "batch": w["batch"], "batch_prefill_len": w["prefill_len"],
                  "batch_decode_len": w["decode_len"], "ready_s": batch["ready_s"], "start_s": start,
                  "device_wait_s": start - batch["ready_s"]}
        services.append({**common, "finish_s": free[window], "service_s": service,
                         "prefill_s": times["0"], "decode_s": service - times["0"]})
        for r in batch["requests"]:
            finish = start + times[str(r["decode_len"])]
            requests.append({**common, **r, "finish_s": finish,
                             "batch_wait_s": batch["ready_s"] - r["arrival_s"],
                             "queue_wait_s": start - r["arrival_s"],
                             "ttft_s": start + times["1"] - r["arrival_s"],
                             "e2e_s": finish - r["arrival_s"]})
    return requests, services


def placement_metrics(services, pd_services):
    assert [(b["window"], b["batch_index"]) for b in services] == [
        (b["window"], b["batch_index"]) for b in pd_services]
    total = sum(b["service_s"] for b in services)
    pd_total = sum(b["service_s"] for b in pd_services)
    return {"batches": len(services), "service_total_s": total, "pd_service_total_s": pd_total,
            "service_reduction_vs_pd": 1 - total / pd_total,
            "prefill_total_s": sum(b["prefill_s"] for b in services),
            "decode_total_s": sum(b["decode_s"] for b in services),
            "service_s_p50": float(np.percentile([b["service_s"] for b in services], 50)),
            "service_s_p95": float(np.percentile([b["service_s"] for b in services], 95)),
            "batch_win_rate_vs_pd": sum(b["service_s"] < p["service_s"]
                                        for b, p in zip(services, pd_services)) / len(services)}


def metrics(requests, services, pd_services):
    result = placement_metrics(services, pd_services)
    ends = defaultdict(float)
    for b in services:
        ends[b["window"]] = max(ends[b["window"]], b["finish_s"])
    duration = sum(ends.values())
    tokens = sum(r["decode_len"] for r in requests)
    result.update(requests=len(requests), windows=len(ends), online_duration_s=duration,
                  actual_output_tokens=tokens, output_tokens_per_s=tokens / duration)
    for key in ("batch_wait_s", "device_wait_s", "queue_wait_s", "ttft_s", "e2e_s"):
        for q in (50, 95):
            result[f"{key}_p{q}"] = float(np.percentile([r[key] for r in requests], q))
    return result


def length_bucket(length):
    low = 1
    for high in (64, 256, 512, 1024, 2048, 4096, 8192):
        if length <= high:
            return f"{low}-{high}"
        low = high + 1
    return ">8192"


def aggregate(out, report):
    shapes = read_json(out / "shapes.json")
    manifests = {rate: read_json(out / f"batches_{rate}x.json") for rate in RATES}
    pd_profiles = load_profiles(out, "pd", shapes)
    pd_rows = {rate: service_rows(batches, pd_profiles, "pd", rate)[1] for rate, batches in manifests.items()}
    report.mkdir(parents=True, exist_ok=True)
    summaries, windows, breakdowns = [], [], []
    for method in METHODS:
        profiles = load_profiles(out, method, shapes)
        all_requests, all_services = [], []
        for rate, batches in manifests.items():
            requests, services = service_rows(batches, profiles, method, rate)
            common = {"method": method, "rate": rate}
            summaries.append({**common, **metrics(requests, services, pd_rows[rate])})
            for window in sorted({b["window"] for b in services}):
                rows = [b for b in services if b["window"] == window]
                reference = [b for b in pd_rows[rate] if b["window"] == window]
                window_requests = [r for r in requests if r["window"] == window]
                windows.append({**common, "window": window, **metrics(window_requests, rows, reference)})
            for axis in ("batch", "batch_prefill_len", "batch_decode_len"):
                labels = [str(b[axis]) if axis == "batch" else length_bucket(b[axis]) for b in services]
                for label in sorted(set(labels)):
                    positions = [i for i, value in enumerate(labels) if value == label]
                    breakdowns.append({**common, "axis": axis, "range": label,
                                       **placement_metrics([services[i] for i in positions],
                                                           [pd_rows[rate][i] for i in positions])})
            all_requests.extend(requests)
            all_services.extend(services)
        folder = out / "results" / method
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder / "requests.csv", all_requests)
        write_csv(folder / "batches.csv", all_services)
    write_csv(report / "metrics.csv", summaries)
    write_csv(report / "window_metrics.csv", windows)
    write_csv(report / "breakdowns.csv", breakdowns)
    for name in ("selection.json", "sample_statistics.json", "bifocal_params.json"):
        shutil.copy2(out / name, report / name)
    write_json(report / "summary.json", {"completed_at": datetime.now(timezone.utc).isoformat(),
                                        "simulation_only": True, "metrics": summaries})
    write_report(out, report, summaries)


def write_report(out, report, rows):
    import matplotlib.pyplot as plt
    selection, sample = read_json(out / "selection.json"), read_json(out / "windows.json")
    lines = ["# BurstGPT 固定时间窗泛化结果", "",
             "以下为解析模拟结果。主指标为相对 PD 的总服务耗时降幅，不包含组批、排队或算法 CPU 时间。",
             "", "## 数据与模型", "",
             f"从完整 CSV 的 {sample['source_records']:,} 条记录中排除输入超过 8192 的 "
             f"{sample['excluded_input_over_8192']:,} 条；固定种子 {sample['seed']}，"
             f"使用 {sample['window_count']}×{sample['requests_per_window']} 条新请求。",
             "固定 1 秒窗；窗末组批，batch 上限 16，溢出按到达顺序拆分。原速及 10×、20×、50× 各自重新组批。",
             "同一到达率下所有方法共享完全相同的请求和批次清单。每批冷启动、已知最长输出、按最长输入和输出形状执行。",
             "", "| 方案 | 所选 seed | 实际训练环境步 | 196 工况 Final 分数 |",
             "| --- | ---: | ---: | ---: |"]
    for variant, row in selection["selected"].items():
        lines.append(f"| {variant} | {row['seed']} | {row['actual_timesteps']:,} | {row['normalized_latency']:.6f} |")
    lines += ["", "每种方案在测试前按合成工况选择一个 Final；这些不是三 seed 均值。Bifocal 使用此前固定的共用参数，保留搜索生成的原计划。",
              "", "## 主实验：放置泛化", "",
              "降幅 = 1 − 各批服务耗时之和 / PD 对应各批服务耗时之和；正值为改善。重复形状按实际批次出现次数计入。",
              "", "| 到达率 | 方法 | 总服务 / s | 相对 PD 降幅 | prefill / s | decode / s | 单批 P50 / s | 单批 P95 / s | 逐批胜率 |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in sorted(rows, key=lambda r: (r["rate"], METHODS.index(r["method"]))):
        lines.append(f"| {row['rate']}× | {row['method']} | {row['service_total_s']:.4f} | "
                     f"{row['service_reduction_vs_pd']:+.2%} | {row['prefill_total_s']:.4f} | {row['decode_total_s']:.4f} | "
                     f"{row['service_s_p50']:.4f} | {row['service_s_p95']:.4f} | {row['batch_win_rate_vs_pd']:.2%} |")
    lines += ["", "![总服务耗时降幅](figures/service_reduction.png)", "", "## 补充：在线回放", "",
              "组批、排队、TTFT 与 E2E 均按请求统计；吞吐使用真实输出 token 数，分母包含各片段的到达空闲及排空时间。它不代表硬件峰值吞吐。",
              "", "| 到达率 | 方法 | 组批 P95 / s | 设备排队 P95 / s | TTFT P95 / s | E2E P95 / s | token/s |",
              "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in sorted(rows, key=lambda r: (r["rate"], METHODS.index(r["method"]))):
        lines.append(f"| {row['rate']}× | {row['method']} | {row['batch_wait_s_p95']:.4f} | "
                     f"{row['device_wait_s_p95']:.4f} | {row['ttft_s_p95']:.4f} | {row['e2e_s_p95']:.4f} | "
                     f"{row['output_tokens_per_s']:.4f} |")
    lines += ["", "原库时间戳只有整数秒。倍率是人为缩放，不代表恢复毫秒级事件；本实验不涵盖未知 EOS、热缓存持续服务或队列感知决策。",
              "", "[全部指标与 P50/P95](metrics.csv) · [逐片段结果](window_metrics.csv) · [按实际 batch 与最长长度分项](breakdowns.csv)",
              "", "[选模记录](selection.json) · [请求与批次分布](sample_statistics.json) · [固定 Bifocal 参数](bifocal_params.json)"]
    (report / "README.md").write_text("\n".join(lines) + "\n")
    figures = report / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHODS:
        values = sorted((r for r in rows if r["method"] == method), key=lambda r: r["rate"])
        ax.plot([r["rate"] for r in values], [100 * r["service_reduction_vs_pd"] for r in values],
                "o-", linewidth=0.8, markersize=3, label=method)
    ax.set(xlabel="Arrival-rate multiplier", ylabel="Total service reduction vs PD (%)", xticks=RATES)
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "service_reduction.png", dpi=160)
    fig.savefig(figures / "service_reduction.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare_parser = stages.add_parser("prepare", help="Freeze models and sample only after training is complete")
    for name in ("root", "source", "params", "out"):
        prepare_parser.add_argument(name, type=Path)
    profile_parser = stages.add_parser("profile")
    profile_parser.add_argument("out", type=Path)
    profile_parser.add_argument("method", choices=METHODS)
    profile_parser.add_argument("--workers", type=int, default=64)
    report_parser = stages.add_parser("report")
    report_parser.add_argument("out", type=Path)
    report_parser.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root, args.source, args.params, args.out)
    elif args.stage == "profile":
        profile_method(args.out, args.method, args.workers)
    else:
        aggregate(args.out, args.report)


if __name__ == "__main__":
    main()
