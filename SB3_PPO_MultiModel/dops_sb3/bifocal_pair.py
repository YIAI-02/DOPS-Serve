"""用同工况热启动实测值分别筛选 Prefill 与 Decode，组合后重新连续回放。"""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

from .bifocal_warm_search import measure, rank, write_rows
from .execution import ensure_new_output


def shortlist(entries, phase, top):
    field = f"warm_{phase}_ms"
    # 忽略 1e-8 ms 内的计时舍入差，按名称稳定打破平局。
    selected = {}
    for name in sorted(entries, key=lambda k: (round(float(entries[k][0][field]), 8), k)):
        with gzip.open(entries[name][1], "rt") as f:
            data = json.load(f)
        plans = {x["step"]: x["plan"] for x in data["plans"]
                 if (x["step"] == 0) == (phase == "prefill")}
        if all(plans != other for _, other in selected.values()):
            selected[name] = data["params"], plans
            if len(selected) == top:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--case", nargs=3, type=int, default=(4, 128, 16), metavar=("BS", "P", "D"))
    parser.add_argument("--top", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.top, args.workers) < 1:
        parser.error("入选数和进程数必须为正")
    case = tuple(args.case)
    subdir = "b{}_p{}_d{}".format(*case)
    settings = dict(seed=0, refresh_interval=4, warm_rounds=3, fixed_plan=True,
                    resident=True, environment=json.loads((args.sources[0] / "spec.json").read_text())["environment"])
    entries = {}
    for source in args.sources:
        spec = json.loads((source / "spec.json").read_text())
        if list(case) not in spec["cases"] or any(spec.get(k) != v for k, v in settings.items()):
            parser.error(f"来源工况或环境不匹配 {source}")
        with (source / subdir / "ranking.csv").open() as f:
            for row in csv.DictReader(f):
                name = row["name"]
                if name in ("PD", "PPO"):
                    continue
                if name in entries:
                    parser.error(f"重复候选名 {name}")
                entries[name] = row, source / subdir / f"{name}.json.gz"
    pre = shortlist(entries, "prefill", args.top)
    dec = shortlist(entries, "decode", args.top)
    pairs = {f"{p}__{d}": dict(prefill=pre[p][0], decode=dec[d][0]) for p, d in product(pre, dec)}
    root = ensure_new_output(args.out)
    root.mkdir(parents=True, exist_ok=False)
    environment = root / "environment.json"
    environment.write_text(json.dumps(settings["environment"], indent=2))
    folder = root / subdir
    folder.mkdir()
    spec = dict(**settings, params=pairs, cases=[case], sources=list(map(str, args.sources)),
                prefill=list(pre), decode=list(dec), objective="mean(total_ms[1:4])")
    (root / "spec.json").write_text(json.dumps(spec, indent=2))
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(measure, folder, case, "PD", None, environment=environment)]
        for p, d in product(pre, dec):
            key = f"{p}__{d}"
            jobs.append(pool.submit(measure, folder, case, key, pairs[key],
                                    environment=environment, fixed_plans=pre[p][1] | dec[d][1]))
        for future in as_completed(jobs):
            row = future.result()
            rows[row["name"]] = row
            print(len(rows), len(jobs), row["name"], row["warm_mean_ms"], flush=True)
    write_rows(folder / "ranking.csv", rank(rows))


if __name__ == "__main__":
    main()
