"""在完整的 TP4 计算图上执行 Bifocal 或 PD，不经 PPO 动作接口。"""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import random
import time

import numpy as np

from .bifocal_inputs import OPS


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
    cases = {(b,p,d):(i,n) for b,p,d,i,n in json.loads((folder/"cases.json").read_text())}
    steps = np.load(folder/"steps.npy", mmap_mode="r")
    nodes = np.load(str(prefix)+"_nodes.npy", mmap_mode="r")
    table = np.load(prefix.with_suffix(".npy"), mmap_mode="r")
    assert nodes.shape[1] == 23 and table.shape[1] == 116 and steps.shape[1] == 54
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
    embedding = [0, 0]
    for bound in meta.get("stage_bounds", ()):
        embedding[bound["side"]] += bound["embedding"]
    machine[3:5] -= embedding
    r = Result()
    plan = np.empty((n,len(nodes)), dtype=np.uint32) if record is not None else None
    lib.init(machine.ctypes.data,meta["pim_read_us_B"],nodes.ctypes.data,len(nodes),b,p+d,ct.byref(r))
    if reference is not None:
        reference(lib,meta,steps[i:i+n],nodes,table,params,plan)
    else:
        lib.run(table.ctypes.data,steps[i:].ctypes.data,n,cfg.ctypes.data,RANDOMS.ctypes.data,
                plan.ctypes.data if plan is not None else None)
    lib.release()
    assert r.forwards==n and r.commits==n*len(nodes)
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
    return dict(case=case,params=params,latency_s=r.total*1e-6,prefill_s=r.prefill*1e-6,
                decode_s=r.decode*1e-6,ttft_s=r.first/b*1e-6,e2e_s=r.finish/b*1e-6,
                pipeline_B=r.pipeline,weight_B=r.traffic[0],kv_B=r.traffic[1]+r.traffic[2],activation_B=r.traffic[3],
                score_B=r.traffic[4],reduce_B=r.traffic[5],peaks=list(r.peak),kv_evict=r.evict,
                weight_evict=r.wt_evict,weight_miss=r.miss,forwards=r.forwards,scores=r.scores,
                commits=r.commits,op_counts=counts.tolist(),wall_s=time.monotonic()-start)
