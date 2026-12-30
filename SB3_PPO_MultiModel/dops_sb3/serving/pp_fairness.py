"""Non-training, matched partitions and independent placement controls for PP4."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .bifocal_queue import replay_native
from .pp_replay import ACTIONS, options, replay


def compare(task):
    directory,model,b,p,d = task
    w = dict(model_variant=model,batch=b,prefill_len=p,decode_len=d)
    spec = options()
    results = {}
    pd = replay(w,spec,"pd",record=True)
    plan = [e["rows"] for e in pd.pop("events")]
    results["pd"] = pd
    for label,route,opt,locked in (
            ("original_pd","pd",options("wave"),False),
            ("original_mixed","mixed",options("wave"),False),
            ("same_plan_pd","phase",spec,True),
            ("same_plan_fixed","mixed",spec,True),
            ("allow_mix_fixed","mixed",spec,False)):
        result = replay(w,opt,route,plan=plan if locked else None,record=True,denominator=pd["latency_s"])
        events = result.pop("events")
        if locked:
            assert [e["rows"] for e in events]==plan
        result.pop("segments")
        results[label] = result
    assert abs(results["same_plan_pd"]["latency_s"]-pd["latency_s"]) < 1e-7
    for label,route in (("node_pd","pd"),("node_npu",ACTIONS["npu"]),("node_pim",ACTIONS["pim"]),
                        ("node_fixed",ACTIONS["mixed"]),("node_bifocal","bifocal")):
        result,_ = replay_native(directory,w,spec,route,plan=plan)
        assert result["shapes"]==pd["shapes"] and result["microbatches"]==len(plan)
        results[label] = result
    results["unrestricted_bifocal"],_ = replay_native(directory,w,spec,"bifocal")
    results["original_bifocal"],_ = replay_native(directory,w,options("wave"),"bifocal")
    results["original_node_pd"],_ = replay_native(directory,w,options("wave"),"pd")
    return dict(**w,results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    tasks = [(args.directory,model,*case) for model in ("123b","405b")
             for case in [(8,256,256),(8,64,16),(16,256,16),(4,128,16),(16,512,16)]]
    with args.out.open("x") as dst, ProcessPoolExecutor(args.workers) as pool:
        from concurrent.futures import as_completed
        for task in as_completed([pool.submit(compare,t) for t in tasks]):
            print(json.dumps(task.result(),separators=(",",":")),file=dst,flush=True)


if __name__=="__main__":
    main()
