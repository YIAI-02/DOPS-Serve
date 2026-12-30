"""Original per-node scheduler and PD must advance the same microbatch stream."""
from pathlib import Path
import subprocess

import pytest

from dops_sb3.serving import bifocal_inputs as inp
from dops_sb3.serving.bifocal import dataset, simulate
from dops_sb3.serving.bifocal_reference import compare


@pytest.fixture(scope="module")
def scaled(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    src = Path(inp.__file__).with_name("bifocal_kernel.c")
    subprocess.run(["gcc","-std=c11","-O3","-ffp-contract=off","-fPIC","-shared",
                    str(src),"-lm","-o",str(root/"native.so")],check=True)
    out = root / "input"
    out.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inp, "LENGTHS", (2,))
        shapes = inp.traces(out, {"microbatches":4})
    for model in ("123b","405b"):
        inp.prepare((out,2,model,shapes))
    return root


@pytest.mark.parametrize("model", ["123b","405b"])
def test_scale_schedule(scaled, model):
    meta, cases, steps, nodes, _ = dataset(scaled,2,model)
    i,n = cases[4,2,2]
    assert n == 8 and list(steps[i:i+n,-1]) == [0,1,2,3]*2
    pd1 = simulate(scaled,(2,model,1,2,2),{})
    pd4 = simulate(scaled,(2,model,4,2,2),{})
    assert pd1["latency_s"] < pd4["latency_s"] < 4*pd1["latency_s"]
    assert pd4["pipeline_B"] == 4*3*3*2*meta["hidden"]
    assert pd4["kv_B"] == 4*pd1["kv_B"]
    assert pd4["latency_s"] == pytest.approx(pd4["prefill_s"]+pd4["decode_s"])
    assert pd4["ttft_s"] < pd4["prefill_s"]
    assert pd4["e2e_s"] < pd4["latency_s"]
    assert pd4["weight_B"] == 0
    assert (pd4["forwards"],pd4["microbatches"]) == (2,8)
    params = dict(h=2, gamma=.3, eta=0, amort_alpha=0, fixed_prefill=False,
                  rank_first_decode=True, plan_hint_max=1)
    params["lambda"] = 0
    result = simulate(scaled,(2,model,4,2,2),params)
    assert result["commits"] == n*len(nodes)
    assert result["scores"] > 0 and result["pipeline_B"] == pd4["pipeline_B"]
    if model=="123b":
        assert compare(scaled,(2,model,4,2,2),params,[1,5]) == 2*len(nodes)


@pytest.mark.parametrize("model", ["123b","405b"])
def test_continuous_original(scaled, model):
    import numpy as np
    from dops_sb3.serving.bifocal_queue import replay_native
    from dops_sb3.serving.pp_replay import options
    args = (scaled, dict(model_variant=model,batch=16,prefill_len=128,decode_len=3),
            options(),"bifocal")
    native, ref = replay_native(*args,record=True)
    check, trace = replay_native(*args,record=True,original=[1,5])
    assert native["latency_s"]==pytest.approx(check["latency_s"])
    assert len(ref)==len(trace)==12 and ref[8][2][0,0]<ref[7][2][-1,1]
    for (rows,sides,times),(rr,ss,tt) in zip(ref,trace):
        assert rr == rows
        np.testing.assert_array_equal(ss,sides)
        np.testing.assert_allclose(tt,times)



def test_native_mixed_node_baseline(scaled):
    from dops_sb3.serving.bifocal_queue import replay_native
    from dops_sb3.serving.pp_replay import options, replay
    w = dict(model_variant="123b",batch=16,prefill_len=256,decode_len=4)
    result = replay(w,options(),"pd",record=True)
    node,events = replay_native(scaled,w,options(),"pd",record=True)
    assert node["microbatches"]==result["microbatches"]
    assert node["shapes"]==result["shapes"]
    assert any(s[0]=="mixed" for s in node["shapes"])
    assert [r for r,_,_ in events]==[e["rows"] for e in result["events"]]
    for key in ("pipeline","kv_K","kv_V","all_reduce"):
        assert result["traffic_B"][key]==node["traffic_B"][key]

def test_formal_1n4p_pd(tmp_path,monkeypatch,capsys):
    import json
    import sys
    from dops_sb3.execution import make_evaluator, HARDWARE, ROOT
    from dops_sb3.serving.env import serving_baselines
    from dops_sb3.serving.run_bifocal import main

    work = dict(model_variant="qwen3-14b",batch=16,prefill_len=256,decode_len=4)
    # 仅在测试副本缩小可用容量，短轨迹也会触发 TP 组淘汰和权重重载。
    path = tmp_path/"system2_lut32.json"
    config = json.loads((ROOT/HARDWARE["system2_lut32"]).read_text())
    config["hardware"]["runtime_capacity_ratio"] = .75
    path.write_text(json.dumps(config))
    ev = make_evaluator("qwen3-14b",environment=path)
    opts = dict(warm=True,batch=16,budget=512,chunk=128)
    pd = serving_baselines(ev,work,opts)["prefill_npu_decode_pim"]
    monkeypatch.setattr(sys,"argv",["run_bifocal",str(tmp_path),"--system","2","--model","14b",
                                    "--case","16","256","4","--pd"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["pd_execution"]=="same_batch"
    assert result["weight_B"]>0 and result["cache_stats"]["weights_evicted"]>0
    assert result["latency_s"]==pd["latency_s"]
    assert result["traffic_B"]==pd["traffic_B"]
    assert result["cache_stats"]==pd["cache_stats"]

    # 同一个逐节点执行器强制走 PD，检查 TP 组驱逐和 DMA 时钟，不能只验证 CLI 的分母。
    src = Path(inp.__file__).with_name("bifocal_kernel.c")
    subprocess.run(["gcc","-std=c11","-O3","-ffp-contract=off","-fPIC","-shared",
                    str(src),"-lm","-o",str(tmp_path/"native.so")],check=True)
    folder = tmp_path/"input"
    folder.mkdir()
    shapes = inp.traces(folder, cases_grid=[(16,256,4)])
    assert any(0<len(ds)<len(rows) for _, rows, ds in shapes)
    inp.prepare((folder,2,"qwen3-14b",shapes))
    case = (2,"14b",16,256,4)
    native = simulate(tmp_path,case,{},record=tmp_path/"pd.npy")
    assert native["forwards"] == pd["cache_stats"]["forwards"]
    assert native["latency_s"] == pytest.approx(pd["latency_s"],rel=1e-9)
    assert native["ttft_s"] == pytest.approx(pd["ttft_s"],rel=1e-9)
    assert native["weight_B"] == pd["weight_load_B"]
    assert native["weight_miss"] == pd["cache_stats"]["weight_misses"]
    assert native["weight_evict"] == pd["cache_stats"]["weights_evicted"]
    assert native["kv_B"] == sum(pd["traffic_B"]["kv_"+key] for key in ("K","V"))
    cfg = json.loads((ROOT/"configs/system2_bifocal.json").read_text())["system2_lut32_14b"]["Bifocal"]
    assert compare(tmp_path,case,cfg,[0,2]) == 2*len(dataset(tmp_path,2,"14b")[3])
    assert simulate(tmp_path,case,cfg)["weight_B"]>0


def test_reject_old_projection_table(tmp_path):
    (tmp_path/"input").mkdir()
    (tmp_path/"input"/"s2_14b.json").write_text("{}")
    with pytest.raises(ValueError,match="projection"):
        dataset(tmp_path,2,"14b")
