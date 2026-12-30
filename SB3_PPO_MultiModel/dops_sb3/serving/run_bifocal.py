"""原生 Bifocal、PD 单工况回放和完整执行顺序导出。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..execution import QWEN3, SCALE_MODELS
from .bifocal import dataset, simulate
from .bifocal_reference import compare, original


def export(directory, case, plan, index, path):
    meta,loc,steps,_,_ = dataset(directory,*case[:2])
    i,n = loc[case[2:]]
    assert plan.shape in ((n,len(meta["ids"])), (n,2,len(meta["ids"])))
    with Path(path).open("x",newline="") as stream:
        w = csv.writer(stream)
        first = ["forward"]
        if meta.get("microbatches"):
            first.extend(["microbatch","plan_index"])
            forwards = np.cumsum(steps[i:i+n,-1] == 0)-1
        w.writerow([*first,"phase","active_rows","order","node","device"])
        for j in ([index] if index is not None else range(n)):
            row = steps[i+j]
            location = [forwards[j],row[-1],j] if meta.get("microbatches") else [j]
            decoded = int((row[8:6+3*row[1]:3] >= case[3]).sum())
            phase = "decode" if row[2] else "mixed" if decoded else "prefill"
            parts = [(phase, row[1], plan[j] if plan.ndim==2 else plan[j,0])]
            if plan.ndim==3 and phase=="mixed":
                parts = [("decode", decoded, plan[j,0]), ("prefill", row[1]-decoded, plan[j,1])]
            for phase, active, entries in parts:
                for at,value in enumerate(entries):
                    device = value & 15
                    if device!=15:
                        w.writerow([*location,phase,active,at,meta["ids"][value>>4],meta["devices"][device]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--system",type=int,choices=(1,2),required=True)
    p.add_argument("--model",choices=[m.removeprefix("qwen3-") for m in (*QWEN3, *SCALE_MODELS)],required=True)
    p.add_argument("--case",type=int,nargs=3,metavar=("BS","P","D"),required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pd",action="store_true")
    mode.add_argument("--params",type=Path,help="用原始打分的批量核执行")
    mode.add_argument("--original",type=Path,metavar="PARAMS",help="每一步直接调用 Python BifocalScheduler.schedule")
    mode.add_argument("--saved",type=Path,help="已保存的完整计划 .npy")
    p.add_argument("--csv",type=Path)
    p.add_argument("--forward",type=int,help="只导出指定计划，PP4 使用微批计划索引，从 0 开始")
    p.add_argument("--check",nargs="+",type=int,help="调用原版 Python 调度器比对指定 forward")
    p.add_argument("--engine",default="native")
    pp = p.add_mutually_exclusive_group()
    pp.add_argument("--continuous",action="store_true",help="Native V1 PP4 queue (scale default)")
    pp.add_argument("--legacy-wave",action="store_true",help="Explicit offline historical scale replay")
    args = p.parse_args()
    case = args.system,args.model,*args.case
    if args.model in SCALE_MODELS and args.system != 2:
        p.error("123B and 405B use the System 2 scale profile")
    if args.check and not args.params:
        p.error("--check 需要 --params")
    if args.pd and args.system == 2 and not args.legacy_wave and not args.csv:
        # 1N4P 正式 PD 与训练共用同批执行、TP 组申请和淘汰时序。
        from ..execution import make_evaluator
        from .bifocal_inputs import hardware_file
        from .env import serving_baselines

        scale = args.model in SCALE_MODELS
        model = args.model if scale else "qwen3-"+args.model
        batch,prompt,decode = args.case
        work = dict(model_variant=model,batch=batch,prefill_len=prompt,decode_len=decode)
        serving = json.loads((Path(__file__).parents[2]/"configs"/("fast_scale_288.json" if scale else "fast_qwen3_288.json")).read_text())["serving"]
        ev = make_evaluator(model,environment=hardware_file(args.run,args.system,model))
        pd = serving_baselines(ev,work,serving,pd_only=True)["prefill_npu_decode_pim"]
        print(json.dumps(dict(case=case,forwards=pd["cache_stats"]["forwards"],weight_B=pd["weight_load_B"],**pd)))
        return
    if args.continuous or (args.model in SCALE_MODELS and not args.legacy_wave):
        from .bifocal_queue import replay_native
        if args.model not in SCALE_MODELS or args.saved or args.csv or args.check or args.forward is not None:
            p.error("Continuous scalar replay supports scale --pd, --params or --original")
        serving = json.loads((Path(__file__).parents[2]/"configs/fast_scale_288.json").read_text())["serving"]
        batch,prompt,decode = args.case
        work = dict(model_variant=args.model,batch=batch,prefill_len=prompt,decode_len=decode)
        cfg = args.original or args.params
        params = json.loads(cfg.read_text())["system2_scale_"+args.model]["Bifocal"] if cfg else None
        result,_ = replay_native(args.run,work,serving,"pd" if args.pd else "bifocal",params=params,
                                 original=True if args.original else (),engine=args.engine)
        print(json.dumps(result))
        return
    if args.saved:
        if not args.csv:
            p.error("--saved 需要 --csv")
        plan = np.load(args.saved,mmap_mode="r")
    else:
        import io
        knobs = {}
        config = args.original or args.params
        if config:
            key = f"system2_scale_{args.model}" if args.model in SCALE_MODELS else f"system{args.system}_lut32_{args.model}"
            knobs = json.loads(config.read_text())[key]["Bifocal"]
        if args.check:
            print("matched",compare(args.run,case,knobs,args.check,engine=args.engine))
        buf = io.BytesIO() if args.csv else None
        execute = original if args.original else simulate
        result = execute(args.run,case,knobs,engine=args.engine,record=buf)
        if args.pd:
            result["pd_execution"] = "node_diagnostic"
        print(json.dumps(result))
        if buf is not None:
            buf.seek(0)
            plan = np.load(buf)
    if args.csv:
        export(args.run,case,plan,args.forward,args.csv)


if __name__ == "__main__":
    main()
