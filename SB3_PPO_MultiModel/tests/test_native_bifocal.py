"""用真实 Bifocal 打分和 Python MemoryManager 校验单分片执行。"""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from dops_sb3.execution import HARDWARE, make_evaluator
from dops_sb3.serving import bifocal_inputs as inp
from dops_sb3.serving.bifocal import simulate, dataset
from dops_sb3.serving.bifocal_reference import compare, original
from dops_sb3.serving.device_timeline import Timeline
from dops_sb3.serving.forward import Forward
from dops_sb3.serving.memory_manager import MemoryManager
from dops_sb3.serving.request_scheduler import Row


PARAMS = {"h":3,"gamma":0.4,"rank_first_decode":True,"lambda":0,"eta":0,
          "amort_alpha":0,"fixed_prefill":False,"plan_hint_max":1}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("dag")
    (root/"system2_lut32.json").write_bytes((Path(__file__).parent/"fixtures/simulator_tp4.json").read_bytes())
    out = root / "input"
    out.mkdir()
    src = Path(inp.__file__).with_name("bifocal_kernel.c")
    subprocess.run(["gcc","-std=c11","-O3","-ffp-contract=off","-fPIC","-shared",
                    str(src),"-lm","-o",str(root/"native.so")],check=True)
    shapes = [(False, ((128,0,True),)), (True, ((1,128,True),))]
    for system in (1,2):
        inp.prepare((out,system,"qwen3-4b",shapes))
    steps = [[0,1,0,128,1,0,0,128,0]+[0]*45, [1,1,1,1,1,1,0,1,128]+[0]*45]
    np.save(out/"steps.npy",np.asarray(steps,dtype=np.int32))
    (out/"cases.json").write_text(json.dumps([[1,128,2,0,2]]))
    return root


@pytest.mark.parametrize("system",[1,2])
def test_original_per_node(folder,system):
    case = (system,"4b",1,128,2)
    assert compare(folder,case,PARAMS,[0,1])==4186
    dst = folder/f"s{system}.npy"
    result = simulate(folder,case,PARAMS,record=dst)
    plan = np.load(dst)
    meta,_,_,nodes,_ = dataset(folder,system,"4b")
    python_result = original(folder,case,PARAMS)
    assert python_result["latency_s"] == result["latency_s"]
    assert python_result["scores"] > 0
    assert result["scores"] > result["commits"]
    assert result["weight_B"]==0
    assert all(np.array_equal(np.sort(row>>4),np.arange(2093)) for row in plan)
    where = {meta["ids"][x>>4]:int(x&15) for x in plan[1]}
    for nid,info in zip(meta["ids"],nodes):
        shard = info[3]
        if shard>=0:
            assert where[nid] in (shard if system==2 else 0, 4+shard)
    if system==1:
        assert any(len({where[f"L{l}_{op}_s{k}"]//4 for k in range(4)})>1
               for l in range(36) for op in ("Q","K","V","O","FFN_W1","FFN_W3","FFN_W2"))


@pytest.mark.parametrize("params",[{},PARAMS])
def test_rank_memory_against_python(folder,params):
    # 四个 rank 各有 NPU 与 PIM 的 KV、权重和工作区，用现有管理器逐节点回放。
    f = Forward(make_evaluator("qwen3-4b",environment="tests/fixtures/simulator_tp4.json"))
    case = (2,"4b",1,128,2)
    meta,_,_,nodes,tab = dataset(folder,2,"4b")
    original = meta["capacity"]
    # 缩小容量以强制同时发生冗余 KV 回收和权重重载。
    limit = 2011920384 + 900000
    meta["capacity"]=[limit,limit]
    try:
        result = simulate(folder,case,params,record=folder/"check.npy")
    finally:
        meta["capacity"]=original
    plan = np.load(folder/"check.npy")
    host = kv = evictions = 0
    for rank in range(4):
        mem = MemoryManager(f.hw)
        mem.capacity = [limit,limit]
        for i,(_,_,layer,shard,size,*_) in enumerate(nodes):
            if not size or shard not in (-1,rank):
                continue
            for side in (0,1):
                norm = inp.OPS[nodes[i,0]] in ("Q","K")
                mem.weights.entries[side][(i,"node")]=size-512*norm
                if norm:
                    mem.weights.entries[side][(layer,int(nodes[i,0]))]=512
                mem.used[side]+=size
        mem.peak=mem.used.copy()
        for j,events in enumerate(plan):
            rows=[Row("0",128 if j else 0,1 if j else 128,True)]
            tl=Timeline(f.hw)
            for x in events:
                i,d=int(x>>4),int(x&15)
                op,_,layer,_,size=nodes[i,:5]
                name=inp.OPS[op]
                if name=="AllReduce_O":
                    mem.kv.unpin()
                if d not in (rank,rank+4):
                    continue
                side=d//4
                col={"SV":1,"QK":2,"LM_HEAD":3}.get(name,0)
                ws=int(tab[j,-8+side*4+col])
                if ws>mem.workspace[side]:
                    mem._reserve(side,ws-mem.workspace[side],tl)
                    mem.workspace[side]=ws
                if size:
                    norm=name in ("Q","K")
                    mem.weight(side,(i,"node"),int(size)-norm*512,0,tl)
                    if norm:
                        mem.weight(side,(layer,int(op)),512,0,tl)
                if name in ("K","V"):
                    mem.kv.append(side,layer,name,rows,tl)
                if name in ("QK","SV"):
                    mem.kv.ensure(side,layer,"K" if name=="QK" else "V",rows,0,tl)
            # Python 管理器的字节计数聚合了四个对称 rank。
            host+=tl.bytes["weight"]//4
            kv+=(tl.bytes["kv_K"]+tl.bytes["kv_V"])//4
            mem.finish({"0"} if j else set())
        assert mem.peak==[result["peaks"][rank],result["peaks"][4+rank]]
        evictions+=mem.stats["redundant_blocks_evicted"]
    assert result["weight_B"]==host>0
    assert result["kv_B"]==kv>0
    assert result["kv_evict"]==evictions
    if not params:
        assert evictions>0


def test_partial_warm_system2(tmp_path, folder):
    # 每张 NPU 只有 4 GiB，14B 的单个 TP 分片无法全部驻留。PIM 容量保持不变。
    from dops_sb3.execution import ROOT
    spec = json.loads((ROOT / "tests/fixtures/simulator_tp4.json").read_text())
    for device in spec["hardware"]["devices"]:
        if device["type"] == "npu":
            device.update(mem_capacity_GB=4, mem_bw_GBs=240.64)
    (tmp_path / "system2_lut32.json").write_text(json.dumps(spec))
    (tmp_path / "native.so").symlink_to(folder / "native.so")
    out = tmp_path / "input"
    out.mkdir()
    for name in ("steps.npy", "cases.json"):
        (out / name).symlink_to(folder / "input" / name)
    shapes = [(False, ((128,0,True),)), (True, ((1,128,True),))]
    inp.prepare((out,2,"qwen3-14b",shapes))
    case = (2,"14b",1,128,2)
    meta, _, _, _, _ = dataset(tmp_path,2,"14b")
    assert meta["capacity"] == [4 << 30, 8 << 30]
    pd = simulate(tmp_path,case,{})
    assert pd["weight_B"] > 0 and pd["weight_evict"] > 0
    assert max(pd["peaks"][:4]) <= 4 << 30
    assert compare(tmp_path,case,PARAMS,[0,1]) == 4650
