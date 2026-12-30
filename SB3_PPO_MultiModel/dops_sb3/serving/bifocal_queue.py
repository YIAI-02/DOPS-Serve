"""PP4 per-node replay. Use the same BatchQueue for native Bifocal, PD and controlled routes."""
import ctypes as ct
from collections import Counter
import json
from statistics import mean
from types import SimpleNamespace

import numpy as np

from ..execution import ROOT, HARDWARE, make_evaluator
from .batch_queue import BatchQueue
from .bifocal import Result, RANDOMS, library
from .bifocal_inputs import graph, profile, stage_budget, PROFILE_WIDTH
from .bifocal_reference import bifocal_evaluator, original_step
from .env import requests
from .forward import Forward


def fixed_sides(ids, nodes, bits):
    # Only fixed actions are expanded. Bifocal still scores and commits each TP node.
    q,k,v,qk,sv,o,w1,w3,w2 = map(int,bits)
    sides = [w2,q,k,v,qk,qk,sv,o,o,o,w3,w1,w1,w2,w2,k,v,o,w2]
    return np.array([q if name=="L0_LN" else w2 if name=="FinalNorm" or name.endswith("_Add2")
                     else sides[nodes[i,0]] for i,name in enumerate(ids)],dtype=np.uint8)


def replay_native(directory,w,serving,route,*,plan=None,params=None,original=(),engine="native",record=False):
    name,b,p,d = (w[key] for key in ("model_variant","batch","prefill_len","decode_len"))
    if b>16 or not serving["warm"]:
        raise ValueError("The per-node reference supports up to 16 warm requests per trace")
    if route=="bifocal":
        params = params or json.loads((ROOT/"configs/system2_bifocal.json").read_text())["system2_scale_"+name]["Bifocal"]
        if params["eta"] or params["lambda"] or not 1<=params["h"]<=6:
            raise ValueError("Unsupported native score parameters")
    else:
        params = {}
    path = HARDWARE["system2_scale"]
    if original:
        ev = bifocal_evaluator(params,b,p,d,path,name)
        ev.initial.scheduler.trials = 0
    else:
        ev = make_evaluator(name,environment=path)
    f = Forward(ev)
    f.validate_pipeline([w],serving)
    hw = f.hw
    q = BatchQueue(requests(w),serving,pd=route in ("pd","bifocal"),plan=plan)
    rid = {k:i for i,k in enumerate(q.by_id)}
    ids,nodes = graph(ev)
    meta = dict(ids=ids,devices=list(hw.npus)+[None]*2+list(hw.pims)+["COMM"],
                layers=f.shape.layer_num,hidden=f.shape.dim,npu_tp=2,capacity=[hw.npu_bytes,hw.pim_bytes])
    # The per-rank bound above covers the largest workspace. Check actual DAG weights too.
    stage_budget(meta,ev.config,nodes,np.zeros((1,PROFILE_WIDTH)),[(b,p,d,0,0)],f.shape.vocab_size)
    machine = np.array([meta["layers"],meta["hidden"],2,*meta["capacity"],hw.bandwidth,hw.launch,
                        0,hw.layers_per_stage],dtype=np.int64)
    for bound in meta["stage_bounds"]:
        machine[3+bound["side"]] -= bound["embedding"]
    lib = library(directory,engine)
    lib.enqueue_at.argtypes = [ct.c_double,ct.c_void_p]
    lib.pipeline_times.argtypes = [ct.c_void_p]
    lib.run_mixed_pd.argtypes = [ct.c_void_p]*6
    lib.run_mixed_pd.restype = None
    lib.enqueue_at.restype = lib.pipeline_times.restype = None
    if original:
        lib.begin.argtypes = [ct.c_void_p]*3
        lib.begin.restype = lib.finish.restype = None
        for func in (lib.event,lib.price,lib.clock_us,lib.rank_us):
            func.restype = ct.c_double
    stats = Result()
    cfg = np.array([params.get(k,0) for k in ("h","gamma","amort_alpha","fixed_prefill","rank_first_decode")]+[d,p],float)
    lib.init(machine.ctypes.data,1e6*f.cost.pim_read_time(1<<20,f.devices[1])/(1<<20),
             nodes.ctypes.data,len(nodes),b,p+d,ct.byref(stats))
    previous,profiles = {},{}
    shapes = Counter()
    occupied, busy = np.zeros(4), np.zeros((4,2))
    sides = fixed_sides(ids,nodes,route) if route not in ("pd","bifocal") else None
    times = np.zeros((4,5))
    records = []
    dma_us = 0.

    def prepare(rows,dec):
        pure = len(dec)==len(rows)
        shape = tuple((r.tokens,r.history,r.output) for r in rows)
        ds = tuple(str(i) for i,r in enumerate(rows) if r.request_id in dec)
        if (shape,ds) not in profiles:
            profiles[shape,ds] = profile(f,pure,shape,previous,set(ds))
        tab = profiles[shape,ds]
        finished = sum(1<<rid[r.request_id] for r in rows
                       if r.history+r.tokens==q.by_id[r.request_id].input_length+q.by_id[r.request_id].output_length-1)
        tokens = sum(r.tokens for r in rows)
        step = np.zeros(55,dtype=np.int32)
        step[:6] = [0,len(rows),int(pure),tokens,sum(r.output for r in rows),finished]
        step[6:6+3*len(rows)] = [x for r in rows for x in (rid[r.request_id],r.tokens,r.history)]
        step[-1] = q.issued
        return step,tab

    def run(rows,now,dec):
        nonlocal dma_us
        pure = len(dec)==len(rows)
        step,tab = prepare(rows,dec)
        tokens = int(step[3])
        joint = route=="pd" and bool(dec) and not pure
        lib.enqueue_at(now, sides.ctypes.data if sides is not None else None)
        plan_row = np.empty(len(nodes)*(2 if joint else 1),np.uint32) if record else None
        ptr = plan_row.ctypes.data if record else None
        if joint:
            prompt,pc = prepare([r for r in rows if r.request_id not in dec],set())
            decode,dc = prepare([r for r in rows if r.request_id in dec],dec)
            step[4] = prompt[4]
            lib.run_mixed_pd(step.ctypes.data,prompt.ctypes.data,pc.ctypes.data,
                             decode.ctypes.data,dc.ctypes.data,ptr)
        elif original is True or (original and q.issued in original):
            estimate = f.cost.estimate_activation_bytes
            try:
                original_step(lib,ev,meta,nodes,tab,step,ptr,p+d,params)
            finally:
                f.cost.estimate_activation_bytes = estimate
        else:
            lib.run(tab.ctypes.data,step.ctypes.data,1,cfg.ctypes.data,RANDOMS.ctypes.data,ptr)
        lib.pipeline_times(times.ctypes.data)
        occupied[:] += times[:,1]-times[:,0]
        busy[:] += times[:,2:4]
        dma_us += 3*(hw.launch+2*tokens*f.shape.dim/(1000*hw.bandwidth))
        shapes["decode" if pure else "mixed" if dec else "prefill",len(rows),tokens] += 1
        if record:
            records.append((rows,plan_row,times.copy()))
        return SimpleNamespace(rows=rows,end=stats.total)

    while rows := q.next_rows(lambda job,freed:None):
        q.submit(rows,run)
    lib.release()
    assert not (stats.evict or stats.wt_evict or stats.miss)
    mixed = sum(n for (phase,_,_),n in shapes.items() if phase=="mixed") if route=="pd" else 0
    assert stats.forwards == q.issued and stats.commits == (q.issued+mixed)*len(nodes)
    elapsed = q.now-q.origin
    tpot = [r["tpot_us"] for r in q.results if r["tpot_us"] is not None]
    rates = busy / elapsed / [2,4]
    result = dict(model=name,route=route,scheduler=serving["pipeline"],latency_s=elapsed*1e-6,ttft_s=mean(r["ttft_us"] for r in q.results)*1e-6,
                  tpot_s=mean(tpot)*1e-6 if tpot else None, output_tokens_per_s=sum(r["outputs"] for r in q.results)*1e6/elapsed,
                  microbatches=q.issued,peak_inflight=q.peak_flights,shapes=[[*k,c] for k,c in shapes.items()],
                  stage_busy=rates.tolist(),busy=rates.mean(0).tolist(),bubble=1-occupied.mean()/elapsed,
                  pp_dma_us=dma_us,traffic_B=dict(zip(("weight","kv_K","kv_V","activation","attention_scores","all_reduce"),
                                                    stats.traffic),pipeline=stats.pipeline),
                  commits=stats.commits, scores=stats.scores+(ev.initial.scheduler.trials if original else 0),
                  weight_evictions=stats.wt_evict,kv_evictions=stats.evict)
    return result,records
