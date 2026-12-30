"""在完整的 TP4 计算图上执行 Bifocal 或 PD，不经 PPO 动作接口。"""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import random
import time

import numpy as np

from ..execution import ROOT
from .bifocal_inputs import OPS, hardware_file, profile, PROFILE_WIDTH
from ..execution import make_evaluator
from .forward import Forward


class Result(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("total","prefill","decode","first","finish")] + [
        ("traffic",ct.c_int64*6), ("peak",ct.c_int64*8),
        *[(k,ct.c_int64) for k in ("evict","wt_evict","miss","forwards","scores","commits")],
        ("choices",ct.c_int64*(2*19*2)), ("pipeline",ct.c_int64)]


@lru_cache
def dataset(directory, system, model):
    folder = Path(directory) / "input"
    prefix = folder / f"s{system}_{model}"
    meta = json.loads(prefix.with_suffix(".json").read_text())
    config = json.loads((ROOT / hardware_file(directory,system,model)).read_text())
    for key in ("npu_projection_cycles", "pim_prefill_softmax_cycles"):
        if meta.get(key) != config["fast_model"].get(key):
            raise ValueError(f"Regenerate Bifocal inputs for the current {key} calibration")
    scale = bool(meta.get("layers_per_stage"))
    if not scale and not meta.get("same_batch"):
        raise ValueError("Regenerate same-batch Bifocal inputs")
    if scale and "microbatches" not in meta:
        raise ValueError("Regenerate scale inputs and rebuild the native kernel for pipeline parallelism")
    kind = "scale_" if scale else ""
    cases = {(b,p,d):(i,n) for b,p,d,i,n in json.loads((folder/(kind+"cases.json")).read_text())}
    steps = np.load(folder/(kind+"steps.npy"), mmap_mode="r")
    nodes = np.load(str(prefix)+"_nodes.npy", mmap_mode="r")
    table = np.load(prefix.with_suffix(".npy"), mmap_mode="r")
    assert nodes.shape[1] == 23 and table.shape[1] == PROFILE_WIDTH and steps.shape[1] == (55 if scale else 54)
    return meta, cases, steps, nodes, table


@lru_cache
def library(directory, name):
    lib = ct.CDLL(str((Path(directory)/(name+".so")).resolve()))
    ptr, num = ct.c_void_p, ct.c_int
    lib.init.argtypes = [ptr, ct.c_double, ptr, num, num, num, ct.POINTER(Result)]
    lib.run.argtypes = [ptr, ptr, num, ptr, ptr, ptr]
    lib.init.restype = lib.run.restype = lib.release.restype = None
    return lib


rng = random.Random(0)
RANDOMS = np.array([rng.random() for i in range(65536)], dtype=np.float64)


@lru_cache
def serving_layout(directory, system, model):
    """1N4P 使用训练端真实预热快照。NPU 同组的四个分片共用容量，Norm 只存一份。"""
    from .env import prime

    meta, _, _, nodes, _ = dataset(directory, system, model)
    f = Forward(make_evaluator("qwen3-"+model, environment=hardware_file(directory,system,model)))
    memory, _ = prime(f)
    order, weights = {}, {}
    sequence = ("LN","Q","K","K_write","V","V_write","QK","Softmax","SV","O",
                "AllReduce_O","Add1","LN2","W3","W1","SwiGLU","W2","AllReduce_FFN","Add2","LM_HEAD")
    for i, (name, node) in enumerate(zip(meta["ids"], nodes)):
        op, _, layer, shard, size = map(int, node[:5])
        kind = OPS[op]
        if kind == "Add":
            kind = name.split("_")[1]
        order.setdefault((layer, sequence.index(kind)), []).append(i)
        if size:
            key = {"LN":"ATTN_NORM", "LN2":"FFN_NORM"}.get(kind, kind)
            if layer == meta["layers"]:
                layer = -1
                if name == "FinalNorm":
                    key = "FINAL_NORM"
            weights.setdefault((layer, key), []).append((i, shard))
            if kind in ("Q", "K"):
                weights[layer, key+"_NORM"] = [(len(nodes)+2*layer+int(kind=="K"), -1)]
    waves = [[len(ids), *ids, *([-1]*(4-len(ids)))] for _, ids in sorted(order.items())]
    warm = []
    for side, entries in enumerate(memory.weights.entries):
        for key, size in entries.items():
            ids = weights[key]
            for rank in range(len(f.hw.devices(side))):
                local = [i for i,r in ids if not side or r in (-1,rank)]
                warm.extend((4*side+rank, i, size//len(local)) for i in local)
    return np.array(waves, np.int32), np.array(warm, np.int64), f


def mixed_pd(lib, f, steps, table, p, cfg, plan):
    """只在同一批内创建两份执行子图，按原始行号共同结算。"""
    lib.run_mixed_pd.argtypes = [ct.c_void_p]*6
    lib.run_mixed_pd.restype = None
    extra = 0
    for j, step in enumerate(steps):
        rows = step[6:].reshape(-1,3)[:step[1]]
        dec = rows[:,2] >= p
        ptr = plan[j].ctypes.data if plan is not None else None
        if step[2] or not dec.any():
            lib.run(table.ctypes.data,step.ctypes.data,1,cfg.ctypes.data,RANDOMS.ctypes.data,ptr)
            continue
        parts = []
        for phase in (False, True):
            selected = rows[dec == phase]
            shape = tuple((int(t),int(h),bool(h+t>=p)) for _,t,h in selected)
            part = np.zeros_like(step)
            part[:5] = [0,len(shape),int(phase),sum(x[0] for x in shape),sum(x[2] for x in shape)]
            part[6:6+selected.size] = selected.ravel()
            parts.extend((part,profile(f,phase,shape,{})))
        lib.run_mixed_pd(step.ctypes.data,*(a.ctypes.data for a in parts),ptr)
        extra += 1
    return extra


def simulate(directory, case, params, *, engine="native", record=None, reference=None):
    start = time.monotonic()
    system, model, b, p, d = case
    meta, cases, steps, nodes, table = dataset(directory, system, model)
    i,n = cases[b,p,d]
    lib = library(directory, engine)
    cfg = np.array([params.get(k,0) for k in ("h","gamma","amort_alpha","fixed_prefill","rank_first_decode")] + [d,p], dtype=np.float64)
    if params:
        assert params["eta"] == params["lambda"] == 0 and 1 <= params["h"] <= 6
    machine = np.array([meta["layers"],meta["hidden"],meta["npu_tp"],*meta["capacity"],
                        meta["link"],meta["launch"],meta.get("qk_norm", True),
                        meta.get("layers_per_stage", 0)], dtype=np.int64)
    # 输入嵌入不在计算图中。先预留常驻容量，统计峰值时再计入。
    embedding = list(meta.get('embedding', (0, 0)))
    for bound in meta.get("stage_bounds", ()):
        embedding[bound["side"]] += bound["embedding"]
    machine[3:5] -= embedding
    if meta.get("layers_per_stage") and lib.pipeline_step_bytes() != steps.strides[0]:
        raise ValueError("Rebuild the native kernel for these pipeline inputs")
    r = Result()
    grouped = not meta.get("layers_per_stage") and meta["npu_tp"] == 1
    shape = (n,2,len(nodes)) if grouped and not params else (n,len(nodes))
    plan = np.full(shape,15,dtype=np.uint32) if record is not None else None
    lib.init(machine.ctypes.data,meta["pim_read_us_B"],nodes.ctypes.data,len(nodes),b,p+d,ct.byref(r))
    if grouped:
        order, warm, forward = serving_layout(directory, system, model)
        lib.serving_layout.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
        lib.serving_layout.restype = None
        lib.serving_layout(order.ctypes.data, warm.ctypes.data, len(warm), p)
    extra = 0
    if reference is not None:
        reference(lib,meta,steps[i:i+n],nodes,table,params,plan)
    elif grouped and not params:
        extra = mixed_pd(lib, forward, steps[i:i+n], table, p, cfg, plan)
    else:
        lib.run(table.ctypes.data,steps[i:].ctypes.data,n,cfg.ctypes.data,RANDOMS.ctypes.data,
                plan.ctypes.data if plan is not None else None)
    lib.release()
    assert r.forwards==n and r.commits==(n+extra)*len(nodes)
    for d in (*range(meta["npu_tp"]), *range(4,8)):
        r.peak[d] += embedding[d//4]
        assert r.peak[d] <= meta["capacity"][d//4]
    if meta.get("layers_per_stage"):
        hops = (meta["layers"]-1)//meta["layers_per_stage"]
        assert r.pipeline == hops*2*meta["hidden"]*int(steps[i:i+n,3].sum())
        assert not (r.miss or r.evict or r.wt_evict)
    if record is not None:
        np.save(record, plan)
    counts = np.ctypeslib.as_array(r.choices).reshape(2,len(OPS),2)
    forwards = int(np.count_nonzero(steps[i:i+n,-1] == 0)) if meta.get("microbatches") else n
    return dict(case=case,params=params,latency_s=r.total*1e-6,prefill_s=r.prefill*1e-6,
                decode_s=r.decode*1e-6,ttft_s=r.first/b*1e-6,e2e_s=r.finish/b*1e-6,
                pipeline_B=r.pipeline,weight_B=r.traffic[0],kv_B=r.traffic[1]+r.traffic[2],activation_B=r.traffic[3],
                score_B=r.traffic[4],reduce_B=r.traffic[5],peaks=list(r.peak),kv_evict=r.evict,
                weight_evict=r.wt_evict,weight_miss=r.miss,forwards=forwards,microbatches=r.forwards,scores=r.scores,
                commits=r.commits,op_counts=counts.tolist(),wall_s=time.monotonic()-start)
