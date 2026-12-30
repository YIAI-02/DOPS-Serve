"""Hardware contract and warm, fixed-action replays. No optimization."""
import json
import pytest
from dops_sb3.execution import HARDWARE, ROOT, environment_path, make_evaluator, workload_key
from dops_sb3.serving.env import ServingEnv, prepare_workloads, serving_baselines
from dops_sb3.serving.forward import Forward


@pytest.mark.parametrize("hardware,model,npu,stages", [
    ("system2_lut32","qwen3-4b",1,1), ("system2_scale","123b",2,4),
    ("system2_lut32","qwen3-14b",1,1), ("system2_scale","405b",2,4)])
def test_system2_profiles(hardware,model,npu,stages):
    path = environment_path(hardware,model)
    ev = make_evaluator(model,environment=path)
    f = Forward(ev)
    assert (f.hw.npu_tp,f.hw.tp,f.hw.stages) == (npu,4,stages)
    capacities = (128*2**30,64*2**30) if stages==4 else (44278*2**20,8*2**30)
    assert (f.hw.npu_bytes,f.hw.pim_bytes) == capacities
    assert (f.hw.bandwidth,f.hw.launch) == (128,1)
    for dev,rate,bw in zip(f.devices,[56,.3072],[183.6,138.24]):
        u = f.cost.matmul_utilization[dev.type]
        assert dev.tflops*u["compute"] == pytest.approx(rate)
        assert dev.mem_bw_GBs*2**30/1e9*u["bandwidth"] == pytest.approx(bw)
    assert f.cost.fast_model["launch_us"] == {"npu":1,"pim":10}
    assert f.measured_us("Q",0,4) is None
    if model=="qwen3-4b":
        from dops_sb3.serving.request_scheduler import Row
        row = Row("x",3968,128,False)
        # 显式注意力为每个 PIM 分配分数矩阵、当前 logits 和 mask。
        assert f.workspace_bytes([row],1,True,True,False)==2*128*(2*2560+2*1024)+2*128*4096*(8+8+1)
    if stages==4:
        expected = (88,12288,28672,32768) if model=="123b" else (126,16384,53248,128256)
        assert (f.shape.layer_num,f.shape.dim,f.shape.ffn_dim,f.shape.vocab_size)==expected
        assert f.shape.n_heads == (96 if model=="123b" else 128)
        assert not f.qk_norm
        assert f.hw.layers_per_stage==(22 if model=="123b" else 32)
        assert f.hw.embedding_bytes==2*expected[1]*expected[3]
        f.validate_pipeline([dict(batch=16,prefill_len=4096,decode_len=4096)],dict(budget=512,chunk=128))
    w = dict(model_variant=model,batch=1,prefill_len=8,decode_len=2)
    if stages==4:
        assert workload_key(w)==("mistral_123b_p8_b1_d2" if model=="123b" else "llama_405b_p8_b1_d2")
    opts = dict(warm=True,batch=16,budget=512,chunk=128)
    baselines = serving_baselines(ev,w,opts)
    pd = baselines["prefill_npu_decode_pim"]
    assert pd["weight_load_B"]==0
    env = ServingEnv(variant="C9",environment=path,workloads=[w],serving=opts,evaluators={model:ev},
                     normalizations={}, reward_normalizations={workload_key(w):pd["latency_s"]})
    state,_ = env.reset()
    assert state.shape==(10,)
    env.step([0]*9)
    _,_,done,_,info=env.step([1]*9)
    assert done and info["speedup"]==pytest.approx(1.)
    assert env.traffic["pipeline"] == 2*f.shape.dim*9*(stages-1)
    assert tuple(env.memory.capacity)==tuple(size*stages for size in capacities)
    env.close()


@pytest.mark.parametrize("hardware,model", [("system2_lut32","qwen3-4b"),("system2_scale","123b"),("system2_scale","405b")])
def test_npu_decode_projection_bandwidth(hardware,model):
    from dops_sb3.serving.request_scheduler import Row
    f = Forward(make_evaluator(model,environment=HARDWARE[hardware]))
    for decode in (False,True):
        row = Row("r",128 if decode else 0,1,True)
        phase = "decode" if decode else "prefill"
        profile = f.profile([row],{"r"} if decode else set())
        with f.cost.regular_primitive():
            for side,dev in enumerate(f.devices):
                for name in ("Q","K","V","O","FFN_W1","FFN_W2","FFN_W3","LM_HEAD","QK","SV"):
                    nid = ("" if name=="LM_HEAD" else "L0_")+name+"_s0"
                    node = f.nodes[nid]
                    rd,wr = f.cost.estimate_activation_bytes(node,1,1,phase)
                    mem,compute,launch = f.cost._fast_stage(node,dev,1,1,phase,node.weight_size)
                    projection = name not in ("QK","SV")
                    rate = .8 if decode and side==0 and projection else .9
                    assert mem == pytest.approx((rd+wr+node.weight_size)/(dev.mem_bw_GBs*2**30*rate))
                    if side or not projection:
                        rate_compute = f.cost.matmul_utilization[dev.type]["compute"]
                        flops = f.cost.estimate_flops(node,1,1,phase)
                        assert compute == pytest.approx(flops/(dev.tflops*1e12*rate_compute))
                    if projection:
                        us,_ = profile(name.removeprefix("FFN_"),side,1)
                        repeats = 4//len(f.hw.devices(side))
                        assert us == pytest.approx(1e6*repeats*(max(mem,compute)+launch))


@pytest.mark.parametrize("model,op,m,cycles", [
    ("qwen3-4b", "W1", 1, 146738),
    ("qwen3-4b", "LM_HEAD", 4, 2508071),
    ("qwen3-14b", "W3", 4, 347840),
    ("qwen3-14b", "W2", 64, 269970 + (299198-269970)*48/112),
    ("123b", "W2", 128, 2998787),
    ("123b", "W2", 512, 3363290),
    ("405b", "W2", 16, 52722521),
    ("405b", "W1", 128, 6994217),
    ("405b", "W2", 128, 53248469),
    ("405b", "W2", 256, 53764807),
    ("405b", "W2", 257, 10200786),
    ("405b", "W1", 129, 4152789),
])
def test_npu_projection_cycles(model,op,m,cycles):
    from dops_sb3.serving.request_scheduler import Row
    hardware = "system2_lut32" if model.startswith("qwen") else "system2_scale"
    f = Forward(make_evaluator(model,environment=HARDWARE[hardware]))
    rows = [Row(str(i),128,1,True) for i in range(m)] if m<=16 else [Row("r",0,m,False)]
    decode = {r.request_id for r in rows} if m<=16 else set()
    us,_ = f.profile(rows,decode)(op,0,m)
    assert us == pytest.approx((cycles/1068+1)*(4//f.hw.npu_tp))


@pytest.mark.parametrize("hardware,model,kv,us", [
    ("system2_lut32","qwen3-4b",128,396.0133), ("system2_lut32","qwen3-14b",384,1457.7133),
    ("system2_scale","123b",512,4605.2467), ("system2_scale","405b",512,6134.4233)])
def test_atlas_prefill_softmax(hardware,model,kv,us):
    from dops_sb3.serving.request_scheduler import Row
    f = Forward(make_evaluator(model,environment=HARDWARE[hardware]))
    # ATLAS 逐请求、单分片的计时，含一次启动。14B、123B 使用表内插值。
    rows = [Row(str(i),kv-128,128,False) for i in range(4)]
    profile = f.profile(rows,set())
    assert profile("Softmax",1,512)[0] == pytest.approx(4*us,rel=0.01)


def test_profile_workloads():
    from dops_sb3.execution import QWEN3, SCALE_MODELS
    from dops_sb3.serving.env import sampling_groups
    for grid,order in [("fast_qwen3_288",QWEN3),("fast_scale_288",SCALE_MODELS)]:
        spec=json.loads((ROOT/"configs"/(grid+".json")).read_text())
        prepare_workloads(spec)
        assert len(spec["train"])==288 and spec["serving"]["warm"]
        assert tuple(dict.fromkeys(w["model_variant"] for w in spec["train"]))==order
        groups=sampling_groups(spec["train"],64,"cost")
        assert len(groups)==4 and all(sorted(map(len,g.values()))==[36,36] for g in groups)
    from dops_sb3.serving.bifocal_inputs import hardware_file
    assert hardware_file(ROOT,2,"123b")==HARDWARE["system2_scale"]
    assert hardware_file(ROOT,2,"405b")==HARDWARE["system2_scale"]
    assert hardware_file(ROOT,2,"4b")==HARDWARE["system2_lut32"]
    with pytest.raises(ValueError):
        environment_path("system2_scale","qwen3-8b")
    with pytest.raises(ValueError):
        environment_path("system2_lut32","qwen3-8b")
    with pytest.raises(ValueError):
        environment_path("system2_lut32","405b")
