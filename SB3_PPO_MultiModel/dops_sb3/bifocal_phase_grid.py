"""只交叉开启前瞻的分阶段计划。共用参数的两阶段回放同时作为对照。"""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
import time

from .bifocal_warm import ENV
from .bifocal_warm_search import measure, write_rows
from .execution import ROOT, ensure_new_output


def compare(row, pd, off):
    t = row["warm_mean_ms"]
    return dict(row, reduction_vs_PD_pct=100 * (1 - t / pd),
                reduction_vs_R000_pct=100 * (1 - t / off))


def summary(rows):
    return dict(cases=len(rows), wins_vs_PD=sum(r["reduction_vs_PD_pct"] > 1e-8 for r in rows),
                wins_vs_R000=sum(r["reduction_vs_R000_pct"] > 1e-8 for r in rows),
                mean_reduction_vs_PD_pct=mean(r["reduction_vs_PD_pct"] for r in rows),
                mean_reduction_vs_R000_pct=mean(r["reduction_vs_R000_pct"] for r in rows),
                total_reduction_vs_PD_pct=100 * (1 - sum(r["warm_mean_ms"] for r in rows)
                                                / sum(r["PD_ms"] for r in rows)),
                total_reduction_vs_R000_pct=100 * (1 - sum(r["warm_mean_ms"] for r in rows)
                                                  / sum(r["R000_ms"] for r in rows)))


def load_case(folder, sources, names):
    # 每个计划来自同形状、同硬件和同一个计时协议。R000 与 PD 只用作分母。
    rows, plans = {}, {}
    for root, candidates in sources:
        with (root / folder / "ranking.csv").open() as stream:
            for row in csv.DictReader(stream):
                k = row["name"]
                if k not in names | {"PD", "R000"}:
                    continue
                if k in rows:
                    if k != "PD" or abs(rows[k]["warm_mean_ms"] - float(row["warm_mean_ms"])) > 1e-8:
                        raise ValueError(f"{folder} 来源重复或 PD 不一致 {k}")
                    continue
                rows[k] = {key: float(value) for key, value in row.items()
                           if key.startswith("warm") or key == "cold_ms"}
                if k not in names:
                    continue
                with gzip.open(root / folder / f"{k}.json.gz", "rt") as stream:
                    data = json.load(stream)
                if data["params"] != candidates[k] or data["score_calls"].get("lookahead", 0) <= 0:
                    raise ValueError(f"{folder} {k} 缺少前瞻调用或参数不匹配")
                plans[k] = {item["step"]: item["plan"] for item in data["plans"]}
    return rows, plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True,
                        help="使用第一个来源的工况列表，其余来源提供补充参数或对照")
    parser.add_argument("--prefill", nargs="+", required=True)
    parser.add_argument("--decode", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-inputs", action="store_true", help="允许读取正在生成的扫描目录")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("进程数必须为正")
    settings = dict(seed=0, refresh_interval=4, warm_rounds=3, fixed_plan=True, resident=True,
                    environment=json.loads((args.sources[0] / "spec.json").read_text())["environment"])
    sources, knobs = {}, {}
    for root in args.sources:
        spec = json.loads((root / "spec.json").read_text())
        if any(spec.get(k) != v for k, v in settings.items()):
            parser.error(f"仿真配置不一致 {root}")
        for k, v in spec["params"].items():
            if k in knobs and knobs[k] != v:
                parser.error(f"参数编号冲突 {k}")
            knobs[k] = v
        sources[root] = spec
    names = set(args.prefill + args.decode)
    if any(k in {"R000", "PD"} or knobs[k]["gamma"] <= 0 or knobs[k]["h"] < 2 for k in names):
        parser.error("两个阶段的候选均须开启前瞻")
    cases = list(map(tuple, sources[args.sources[0]]["cases"]))
    pairs = list(product(args.prefill, args.decode))
    out = ensure_new_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    environment = out / "environment.json"
    environment.write_text(json.dumps(settings["environment"], indent=2))
    desc = dict(**settings, sources=list(map(str, args.sources)), cases=cases, prefill=args.prefill,
                decode=args.decode, knobs=knobs, objective="mean(total_ms[1:4])")
    (out / "spec.json").write_text(json.dumps(desc, indent=2))
    pending, records, controls = {}, {}, {}
    todo = list(cases)
    with ProcessPoolExecutor(args.workers) as pool, (out / "progress.jsonl").open("x") as log:
        while todo or pending:
            for case in todo.copy():
                folder = "b{}_p{}_d{}".format(*case)
                inputs = [(path, s["params"]) for path, s in sources.items() if list(case) in s["cases"]]
                unavailable = [path for path, _ in inputs if not (path / folder / "ranking.csv").exists()]
                if unavailable:
                    if not args.wait_inputs or any(path.with_suffix(".exit").exists() for path in unavailable):
                        raise FileNotFoundError(f"{folder} 缺少输入 {unavailable}")
                    continue
                rows, plans = load_case(folder, inputs, names)
                controls[case] = rows["PD"]["warm_mean_ms"], rows["R000"]["warm_mean_ms"]
                (out / folder).mkdir()
                records[case] = {}
                for p, d in pairs:
                    name = f"{p}__{d}"
                    if p == d:
                        records[case][name] = rows[p]
                    else:
                        plan = {0: plans[p][0], **{s: v for s, v in plans[d].items() if s > 0}}
                        params = dict(prefill=knobs[p], decode=knobs[d])
                        f = pool.submit(measure, out / folder, case, name, params, environment=environment, fixed_plans=plan)
                        pending[f] = case, name
                todo.remove(case)
                print(folder, "queued", len(cases) - len(todo), "/", len(cases), flush=True)
            for f in [job for job in pending if job.done()]:
                case, name = pending.pop(f)
                row = f.result()
                records[case][name] = {k: v for k, v in row.items() if k.startswith("warm") or k == "cold_ms"}
                print(json.dumps(dict(case=case, name=name, **records[case][name])), file=log, flush=True)
            if todo or pending:
                time.sleep(2)
    all_rows, best = [], []
    for case in cases:
        pd, off = controls[case]
        group = []
        for p, d in pairs:
            name = f"{p}__{d}"
            row = compare(records[case][name], pd, off)
            group.append(dict(batch=case[0], prompt=case[1], decode=case[2], name=name,
                              prefill_plan=p, decode_plan=d, PD_ms=pd, R000_ms=off, **row))
        group.sort(key=lambda r: (round(r["warm_mean_ms"], 8), r["name"]))
        best.append(group[0])
        all_rows.extend(group)
        write_rows(out / "b{}_p{}_d{}".format(*case) / "ranking.csv", group)
    write_rows(out / "all.csv", all_rows)
    write_rows(out / "best_by_case.csv", best)
    fixed = [dict(name=f"{p}__{d}", **summary([r for r in all_rows if r["name"] == f"{p}__{d}"]))
             for p, d in pairs]
    fixed.sort(key=lambda r: -r["mean_reduction_vs_R000_pct"])
    write_rows(out / "comparison.csv", fixed + [dict(name="per_case_best", **summary(best))])


if __name__ == "__main__":
    main()
