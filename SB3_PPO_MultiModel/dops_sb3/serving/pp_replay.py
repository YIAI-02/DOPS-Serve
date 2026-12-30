"""Non-training PP4 comparisons. All PPO actions here are prescribed, never learned."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from .batch_queue import NATIVE
from pathlib import Path
from time import process_time, perf_counter

from ..execution import HARDWARE, ROOT, make_evaluator, workload_key
from .env import ServingEnv, prepare_workloads

ACTIONS = {"npu":"000000000", "pim":"111111111", "mixed":"000110000"}
EVALUATORS = {}


def options(mode="continuous"):
    if mode=="continuous":
        return dict(NATIVE,pipeline=NATIVE["pipeline"].copy())
    return dict(NATIVE,pipeline=dict(mode=mode,max_inflight=4))


def create(w, serving, variant="C9", denominator=1.):
    name = w["model_variant"]
    if name not in EVALUATORS:
        EVALUATORS[name] = make_evaluator(name,environment=HARDWARE["system2_scale"])
    return ServingEnv(variant=variant,environment=HARDWARE["system2_scale"],serving=serving,
                      workloads=[w],evaluators=EVALUATORS,normalizations={},
                      reward_normalizations={workload_key(w):denominator})


def replay(w, serving, route, *, plan=None, record=False, denominator=1.):
    start, cpu = perf_counter(), process_time()
    env = create(w, serving, denominator=denominator)
    pd = route in ("pd","phase")
    env.reset(options=dict(record=record, pd=pd, plan=plan))
    reward = 0.
    while env.rows:
        if pd:
            # 对锁定的 PD 行逐笔恢复原动作，校验请求划分；策略段另用固定九位动作验证。
            env._advance([0]*9)
        else:
            action = ACTIONS[route]
            _, value, _, _, _ = env.step([int(b) for b in action])
            reward += value
    if not pd:
        assert math.isclose(reward,-env.elapsed_s/denominator)
    assert not env.scheduler.flights and not env.scheduler.logical_blocks
    assert not any(any(m.kv.blocks) for m in env.pipe._projected)
    data = dict(model=w["model_variant"], batch=w["batch"], p=w["prefill_len"], d=w["decode_len"],
                trace=w.get("trace_id","sync"), route=route, **serving["pipeline"],
                latency_s=env.elapsed_s, **env.metrics(), decisions=len(env.decision_log),
                wall_s=perf_counter()-start, cpu_s=process_time()-cpu)
    assert all(0<=v<=1+1e-10 for rates in data["stage_busy"] for v in rates)
    assert not data["weight_load_B"] and not data["cache_stats"].get("weights_evicted")
    assert not env.pipe.events and not any(env.pipe.written)
    if record:
        data.update(events=env.pipe.history,segments=env.decision_log)
    env.close()
    return data


def schedules():
    for name in ("whole","wave","continuous"):
        yield name,options(name)


def irregular(name, delayed=False):
    trace = [dict(request_id=str(i),arrival_ms=([0,80,220,560][i%4] if delayed else 0),
                  input_length=(64,160,256,384)[i%4],output_length=(12,29,8,16)[i%4]) for i in range(8)]
    w = dict(model_variant=name, requests=trace, trace_id="stagger" if delayed else "uneven")
    prepare_workloads(dict(serving={},train=[w],heldout=[]))
    return w


def cases():
    for name in ("123b","405b"):
        for b in (1,4,8,16):
            for p,d in ((64,16),(2048,16),(64,256),(2048,256)):
                yield dict(model_variant=name,batch=b,prefill_len=p,decode_len=d)
        yield dict(model_variant=name,batch=8,prefill_len=256,decode_len=256)
        yield irregular(name)
        yield irregular(name,True)


def run_case(task):
    w,route,label,spec,demo = task
    data = replay(w,spec,route,record=demo)
    return dict(**data, label=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--completed",type=Path,help="Skip already written comparisons from a partial run")
    args = parser.parse_args()
    done = set()
    if args.completed:
        with args.completed.open() as f:
            for r in map(json.loads,f):
                done.add((r["model"],r["batch"],r["p"],r["d"],r["trace"],r["label"],r["route"]))
    jobs = []
    for w in cases():
        for label,spec in schedules():
            for route in ("pd","npu","pim","mixed"):
                key = (w["model_variant"],w["batch"],w["prefill_len"],w["decode_len"],w.get("trace_id","sync"),label,route)
                if key in done:
                    continue
                demo = (w["batch"] in (8,16) and w["prefill_len"] in (64,2048)
                        and w["decode_len"]==16 and route in ("npu","pd"))
                jobs.append((w,route,label,spec,demo))
    jobs.sort(key=lambda t:t[0]["decode_len"] * min(t[0]["batch"],4),reverse=True)
    with args.out.open("x") as f, ProcessPoolExecutor(args.workers) as pool:
        from concurrent.futures import as_completed
        for result in as_completed([pool.submit(run_case,t) for t in jobs]):
            print(json.dumps(result.result(),default=vars,separators=(",",":")),file=f,flush=True)


if __name__ == "__main__":
    main()
