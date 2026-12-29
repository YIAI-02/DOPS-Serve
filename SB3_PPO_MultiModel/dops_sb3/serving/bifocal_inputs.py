"""Qwen3 TP4 同时到达网格。只缓存请求行和 Fast 算子成本，不缓存任何放置决策。"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from ..execution import HARDWARE, QWEN3, SCALE_MODELS, ROOT, make_evaluator
from .forward import Forward
from .request_scheduler import Request, RequestScheduler, Row

LENGTHS = (128, 512, 1024, 2048, 4096)
OPS = ("LN", "Q", "K", "V", "QK", "Softmax", "SV", "O", "Add", "LN2",
       "W3", "W1", "SwiGLU", "W2", "LM_HEAD", "K_write", "V_write", "AllReduce_O", "AllReduce_FFN")
# 最后一层只对当次实际出 token 的行计算 FFN 和输出投影。
TAIL = ("Add", "LN2", "W3", "W1", "SwiGLU", "W2", "LM_HEAD", "AllReduce_FFN")
COLUMNS = OPS + TAIL


def traces(out):
    spec = json.loads((ROOT / "configs/fast_qwen3_288.json").read_text())["serving"]
    if not spec.pop("warm"):
        raise ValueError("Bifocal requires warm serving")
    shapes, steps, cases = {}, [], []
    for b, p, d in product((1, 4, 8, 16), LENGTHS, LENGTHS):
        queue = RequestScheduler([Request(str(i), 0, p, d) for i in range(b)], **spec)
        begin = len(steps)
        while queue.pending:
            # 全部同时到达，无需用模拟时钟判断后续到达。混合批次沿用先 Decode 再 Prefill。
            rows = queue.select(0)
            for dec in (True, False):
                part = [r for r in rows if (r.history >= p) == dec]
                if not part:
                    continue
                key = dec, tuple((r.tokens, r.history, r.output) for r in part)
                idx = shapes.setdefault(key, len(shapes))
                finish = queue.complete(part, 0)
                steps.append([idx, len(part), int(dec), sum(r.tokens for r in part),
                              sum(r.output for r in part), sum(1 << int(i) for i in finish),
                              *[x for r in part for x in (int(r.request_id), r.tokens, r.history)],
                              *([0]*3*(16-len(part)))])
        assert len(queue.results) == b
        cases.append((b, p, d, begin, len(steps)-begin))
    np.save(out / "steps.npy", np.array(steps, dtype=np.int32))
    (out / "cases.json").write_text(json.dumps(cases))
    return tuple(shapes)


def opname(nid):
    if nid == "FinalNorm":
        return "LN2"
    if nid.startswith("LM_HEAD"):
        return "LM_HEAD"
    name = nid.split("_", 1)[1].split("_s")[0].removeprefix("FFN_")
    return "Add" if name in ("Add1", "Add2") else name


def column(nid, layers):
    op = opname(nid)
    if (nid.startswith("L%d_" % (layers-1)) or nid.startswith(("FinalNorm", "LM_HEAD"))) and op in TAIL:
        return len(OPS)+TAIL.index(op)
    return OPS.index(op)


def graph(ev):
    dag, layers = ev.compiler.dag, ev.shape.layer_num
    ids = list(ev.initial.scheduler._get_graph_index(dag).topo)
    pos = {key: i for i, key in enumerate(ids)}
    nodes = []
    for nid in ids:
        n = dag.nodes[nid]
        shard = n.attrs.get("head_shard", n.attrs.get("ffn_shard", -1))
        preds = [pos[p] for p in dag.pred[nid]]
        succs = [pos[p] for p in dag.succ[nid]]
        nodes.append([OPS.index(opname(nid)), column(nid, layers), n.attrs.get("layer", -1),
                      shard, n.weight_size, len(preds), *preds, *([-1]*(4-len(preds))),
                      len(succs), *succs, *([-1]*(12-len(succs)))])
    return ids, np.array(nodes, dtype=np.int32)


def profile(f, dec, group, previous):
    rows = [Row(str(i), h, n, o) for i, (n, h, o) in enumerate(group)]
    t = sum(r.tokens for r in rows)
    outputs = sum(r.output for r in rows)
    compute = f.profile(rows, {r.request_id for r in rows} if dec else set(), individual=True)
    tab = np.zeros(4*len(COLUMNS)+8, dtype=np.float64)
    npu, pim, rd, wr = tab[:-8].reshape(4, -1)
    for j, op in enumerate(COLUMNS):
        m = outputs if j >= len(OPS) else t
        if not m:
            continue
        attn = op in ("QK", "Softmax", "SV")
        key = op, dec, m
        if not attn and key in previous:
            npu[j], pim[j], rd[j], wr[j] = previous[key]
            continue
        if op not in ("K_write", "V_write", "AllReduce_O", "AllReduce_FFN"):
            npu[j], pim[j] = [compute("LN" if op == "LN2" else op, side, m)[0] for side in (0, 1)]
        # 与原版 _edge_data_bytes 使用相同的激活字节口径。实际 KV 缺行由内存管理器另计。
        if attn:
            from ..timing.placement_evaluator import RequestShape
            phase = "decode" if dec else "prefill"
            f.cost.configure_requests(phase, [RequestShape(r.request_id, r.tokens, r.history) for r in rows])
            rd[j], wr[j] = f.cost.estimate_activation_bytes(f.nodes["L0_"+op+"_s0"], len(rows), t, phase)
        else:
            name = {"W1": "FFN_W1", "W2": "FFN_W2", "W3": "FFN_W3", "Add":"Add1"}.get(op, op)
            suffix = "" if op in ("LN", "LN2", "Add", "AllReduce_O", "AllReduce_FFN") else "_s0"
            nid = ("" if op == "LM_HEAD" else "L0_")+name+suffix
            with f.cost.regular_primitive():
                rd[j], wr[j] = f.cost.estimate_activation_bytes(
                    f.nodes[nid], m if dec else 1, 1 if dec else m, "decode" if dec else "prefill")
            previous[key] = npu[j], pim[j], rd[j], wr[j]
    for side in (0, 1):
        for k in range(4):
            tab[-8+4*side+k] = f.workspace_bytes(rows, side, k == 2, k == 1, k == 3)
    return tab


def hardware_file(run, system, model=None):
    # 硬件敏感性实验独立存放配置，生成计时表和 Python 原版核对使用同一份。
    if model in SCALE_MODELS and system != 2:
        raise ValueError("123B and 405B use the System 2 scale profile")
    name = "system2_scale" if model in SCALE_MODELS else f"system{system}_lut32"
    local = Path(run).resolve() / f"{name}.json"
    return local if local.is_file() else HARDWARE[name]


def prepare(job):
    out, system, model, shapes = job
    ev = make_evaluator(model, environment=hardware_file(out.parent,system,model))
    f = Forward(ev)
    ids, nodes = graph(ev)
    hw = f.hw
    name = out / f"s{system}_{model.removeprefix('qwen3-')}"
    meta = dict(layers=f.shape.layer_num, hidden=f.shape.dim, heads=f.shape.n_heads,
                npu_tp=hw.npu_tp, capacity=[hw.npu_bytes, hw.pim_bytes],
                link=hw.bandwidth, launch=hw.launch, pim_read_us_B=1e6*f.cost.pim_read_time(1<<20, f.devices[1])/(1<<20),
                devices=list(hw.npus)+[None]*(4-len(hw.npus))+list(hw.pims)+["COMM"], ids=ids)
    if model in SCALE_MODELS:
        meta["qk_norm"] = False
    np.save(str(name)+"_nodes.npy", nodes)
    previous = {}
    tab = np.stack([profile(f, dec, group, previous) for dec, group in shapes])
    if model in SCALE_MODELS:
        stage_budget(meta, ev.config, nodes, tab, json.loads((out/"cases.json").read_text()), f.shape.vocab_size)
    name.with_suffix(".json").write_text(json.dumps(meta))
    np.save(name, tab)
    print(name, len(ids), len(tab), flush=True)


def stage_budget(meta, cfg, nodes, table, cases, vocab):
    """单批顺序过段。证明每段双侧均能保留全部权重和最大 KV，禁止跨段借容量。"""
    from math import ceil
    pp = cfg["pipeline"]
    width, stages = pp["layers_per_stage"], pp["stages"]
    layers = meta["layers"]
    assert stages == ceil(layers / width) and meta["npu_tp"] in (1, 2)
    slots = max(b * ceil((p+d)/16)*16 for b,p,d,_,_ in cases)
    bounds = []
    for stage in range(stages):
        start, stop = stage*width, min(layers, (stage+1)*width)
        layer = nodes[:,2]
        shard = nodes[:,3]
        weights = nodes[:,4].astype(np.int64)
        here = (layer >= start) & (layer < stop)
        if stop == layers:
            here |= (layer == layers)
        embed = 2*vocab*meta["hidden"] if stage == 0 else 0
        kv = slots * (stop-start) * 2 * 2 * 8 * 128
        for side, ranks in enumerate((meta["npu_tp"], 4)):
            # PIM 按分片存储，未分片的 Norm 在每个设备上驻留。
            size = int(max(weights[here & ((shard % ranks == r) | (shard == -1))].sum()
                           for r in range(ranks)))
            arena = int(table[:, -8:].reshape(-1,2,4)[:,side].max())
            total = size + embed//ranks + kv//ranks + arena
            limit = meta["capacity"][side]
            if total > limit:
                raise ValueError((stage,side,total,limit))
            bounds.append(dict(stage=stage,side=side,weights=size,embedding=embed//ranks,
                               kv=kv//ranks,arena=arena,bound=total,capacity=limit))
    # 无跨段交错、无驱逐时，可复用每组的局部设备时钟，按 layer 区分全部缓存键。
    meta.update(stage_bounds=bounds, layers_per_stage=width, stages=stages,
                capacity=[n*stages for n in meta["capacity"]])



if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    shapes = traces(out)
    print(len(shapes), flush=True)
    jobs = [(out, s, m, shapes) for s, m in product((1, 2), QWEN3)]
    jobs.extend((out, 2, m, shapes) for m in SCALE_MODELS)
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(prepare, jobs))
