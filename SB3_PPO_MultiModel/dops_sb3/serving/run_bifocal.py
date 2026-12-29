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
    assert plan.shape == (n,len(meta["ids"]))
    with Path(path).open("x",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["forward","phase","active_rows","order","node","device"])
        for j in ([index] if index is not None else range(n)):
            row = steps[i+j]
            for at,value in enumerate(plan[j]):
                device = value & 15
                if device!=15:
                    w.writerow([j,"decode" if row[2] else "prefill",row[1],at,
                                meta["ids"][value>>4],meta["devices"][device]])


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
    p.add_argument("--forward",type=int,help="只导出指定 forward，从 0 开始")
    p.add_argument("--check",nargs="+",type=int,help="调用原版 Python 调度器比对指定 forward")
    p.add_argument("--engine",default="native")
    args = p.parse_args()
    case = args.system,args.model,*args.case
    if args.model in SCALE_MODELS and args.system != 2:
        p.error("123B and 405B use the System 2 scale profile")
    if args.check and not args.params:
        p.error("--check 需要 --params")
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
        print(json.dumps(result))
        if buf is not None:
            buf.seek(0)
            plan = np.load(buf)
    if args.csv:
        export(args.run,case,plan,args.forward,args.csv)


if __name__ == "__main__":
    main()
