"""为 Case 2 生成静态到达表。四个模型使用相同的源片段划分。"""
import argparse
import json
from pathlib import Path
from random import Random

from ..execution import ROOT, QWEN3, SCALE_MODELS

# 后三波的仿真毫秒数在训练前写死，所有策略共用同一张表。
WAVES = {"qwen3-4b": (600, 1800, 3000), "qwen3-14b": (2000, 6000, 10000),
         "123b": (30000, 54000, 76000), "405b": (95000, 165000, 245000)}
SEGMENTS = {
    "azure": dict(train=(2, 4, 6, 8), heldout=(3, 7), external=(1, 5)),
    "burstgpt": dict(train=(2, 4, 6, 8), heldout=(1, 7), external=(3, 5)),
}
FAMILIES = ("switch", "long", "change", "burst")


def trace(model, name, rows):
    return dict(model_variant=model, trace_id=name, requests=[
        dict(request_id=str(i), arrival_ms=t, input_length=p, output_length=d)
        for i, t, p, d in rows])


def initial_rows(model):
    if model in SCALE_MODELS:
        return [(0, 64, 176), (1, 65, 177), (2, 72, 178), (3, 80, 179)]
    return [(0, 64, 256)]


def regression(model):
    rows = initial_rows(model) + [(t, p, d) for t, (p, d) in
                                  zip(WAVES[model], ((128, 3), (93, 7), (65, 1)))]
    return trace(model, "regression", [(i, *row) for i, row in enumerate(rows)])


def synthetic(model, split):
    rng = Random(20261231 if split == "train" else 20270101)
    for family in FAMILIES:
        for i in range(16 if split == "train" else 2):
            rows = [(t, p, d + rng.randrange(24)) for t, p, d in initial_rows(model)]
            waves = [round(t * rng.uniform(.94, 1.04), 3) for t in WAVES[model]]
            if family == "burst":
                # 先突发再分散到达，总请求数不超过 16。
                count = rng.randint(8, 16) - len(rows)
                times = [waves[0]] * 3 + sorted(round(rng.uniform(waves[0], waves[-1]), 3)
                                               for _ in range(count - 3))
                rows += [(t, rng.randint(513, 4096), rng.randint(1, 96)) for t in times]
            else:
                for k, t in enumerate(waves):
                    if family == "switch":
                        rows.append((t, 128 if k == 0 else rng.randint(32, 127), rng.randint(1, 9)))
                    elif family == "long":
                        rows.append((t, 513 if k == 0 else rng.randint(512, 4096),
                                     1 if k == 2 else rng.randint(2, 63)))
                    else:
                        rows += [(t, rng.choice((64, 127, 128, 191, 256, 513)), rng.randint(2, 48))
                                 for _ in range(k + 2)]
            yield trace(model, f"{split}_{family}_{i:02d}", [(j, *r) for j, r in enumerate(rows)])


def recorded(model, split, data, refs):
    for dataset, parts in SEGMENTS.items():
        size = 64 if split == "train" else 128
        cref = refs[f"{dataset}_{model}"]
        for seg in parts[split]:
            requests = data[dataset][seg]
            for offset in range(0, 128, size):
                window = requests[offset:offset + size]
                start = window[0][1]
                rate = size / (window[-1][1] - start)
                for speed, scale in (("raw", 1.), ("1.5x", rate / (1.5 * cref)), ("1x", rate / cref)):
                    yield trace(model, f"{split}_{dataset}_{seg}_{offset}_{speed}",
                                [(idx, (t-start)*1000*scale, p, d) for idx, t, p, d in window])


def generate(source, output):
    refs = json.loads((source / "ref.json").read_text())
    data = {}
    for name in SEGMENTS:
        samples = json.loads((source / f"{name}_sample.json").read_text())
        data[name] = {s["id"]: s["requests"] for s in samples}
        ids = [r[0] for rows in data[name].values() for r in rows]
        if len(set(ids)) != len(ids) or any(len(rows) != 128 for rows in data[name].values()):
            raise ValueError(f"Overlapping or incomplete {name} segments")
    for grid, models in (("qwen3", QWEN3), ("scale", SCALE_MODELS)):
        spec = json.loads((ROOT / "configs" / f"fast_{grid}_288.json").read_text())
        for model in models:
            for split in ("train", "heldout"):
                spec[split].extend(synthetic(model, split))
                spec[split].extend(recorded(model, split, data, refs))
        path = output / f"fast_{grid}_mixed.json"
        path.write_text(json.dumps(spec, separators=(",", ":")) + "\n")
        print(path, len(spec["train"]), len(spec["heldout"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/case2_rlplacer_1231")
    parser.add_argument("--output", type=Path, default=ROOT / "configs")
    args = parser.parse_args()
    generate(args.source, args.output)
