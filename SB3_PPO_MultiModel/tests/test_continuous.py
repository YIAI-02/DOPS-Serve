"""RLPlace continuous queue contracts. No policy optimization or GPU."""
from types import SimpleNamespace

import pytest
import numpy as np

from dops_sb3.serving.batch_queue import BatchQueue
from dops_sb3.serving.device_timeline import Hardware, Timeline
from dops_sb3.serving.pipeline import JobTimeline
from dops_sb3.serving.pp_replay import options, create, irregular, replay
from dops_sb3.serving.request_scheduler import Request, Row


def ideal(mode, durations=(1,1,1,1), link=0):
    # Start after the first sampled token. Each remaining request needs two decode iterations.
    hw = Hardware(("n",),("p",),1,1,float("inf"),link,4,1)
    clocks = Timeline(hw)
    requests = [Request(str(i),0,1,3) for i in range(4)]
    # 理想用例锁定 A、B、C、D 的依赖，不靠生产调度器拆分请求。
    plan = [[Row(str(i),j,1,True)] for j in (1,2) for i in range(4)]
    q = BatchQueue(requests,options(mode),plan=plan if mode=="continuous" else None)
    q.history = q.scheduled.copy()
    for k in q.history:
        q.history[k] = q.scheduled[k] = 1
        q.first[k] = 0
    trace = []
    def run(rows,now,dec):
        assert len(rows) == 1 and dec == {rows[0].request_id}
        tl = JobTimeline(clocks,now)
        for stage,elapsed in enumerate(durations):
            t = tl.run("n",tl.fence,elapsed)
            if stage<3:
                tl.handoff(2,t)
        tl.leave_stage()
        trace.append((now,rows[0],tl.spans))
        return SimpleNamespace(rows=rows,end=tl.end)
    while rows := q.next_rows(lambda *_:None):
        q.submit(rows,run)
    assert len(q.results)==4 and not q.flights and not q.logical_blocks
    return q.now,trace


@pytest.mark.parametrize("mode,elapsed",[("wave",14),("continuous",11)])
def test_two_rounds(mode, elapsed):
    t,seq = ideal(mode)
    assert t == elapsed
    assert len(seq)==8
    for n,(now,row,spans) in enumerate(seq):
        assert row == Row(str(n%4),1+n//4,1,True)
        for j,s in enumerate(spans):
            begin = n+j+(3 if mode=="wave" and n>=4 else 0)
            assert (s["start_us"],s["end_us"]) == (begin,begin+1)
        if n>=4:
            assert now >= seq[n-4][2][-1]["end_us"]
    assert (seq[4][2][0]["start_us"]<seq[3][2][-1]["end_us"]) == (mode=="continuous")


def test_uneven_and_communication():
    duration,link = [1,3,2,1],2
    _,seq = ideal("continuous",duration,link)
    free = [0]*4
    tx = [0]*3
    for i,(now,row,spans) in enumerate(seq):
        ready = 0 if i<4 else seq[i-4][2][-1]["end_us"]
        assert now==ready
        for j,s in enumerate(spans):
            start = max(ready,free[j])
            free[j] = start+duration[j]
            assert (s["start_us"],s["end_us"])==(start,free[j])
            if j<3:
                tx[j] = max(free[j],tx[j])+link
                ready = tx[j]


def work(batch=8,p=64,d=5,name="123b"):
    return dict(model_variant=name,batch=batch,prefill_len=p,decode_len=d)


def test_prefill_reservations_cancel_retry():
    e = create(work(1,512,3),options())
    e.reset(options={"record":True})
    pipe,q = e.pipe,e.scheduler
    weights = pipe.usage(0)
    for i in range(4):
        part = pipe.next_rows()
        assert part==[Row("0",128*i,128,i==3)]
        if i==0:
            assert not q.submit(part,lambda *_:None)
            assert q.issued==0 and not q.inflight_tokens
        assert pipe.submit(part,[0]*9)
    assert q.inflight_tokens["0"]==q.scheduled["0"]==512 and q.history["0"]==0
    assert q.logical_blocks["0"]==32 and not any(pipe.written)
    assert pipe.usage(0)[0][0]>weights[0][0] and pipe.usage(0)[1:]==weights[1:]
    assert pipe.busy_until_now()==[0.,0.]
    assert pipe.history[1]["spans"][0]["start_us"] < pipe.history[0]["end"]
    pipe.cancel("0")
    assert q.outstanding["0"] == 4
    assert not pipe.next_rows()
    assert not q.results and not q.flights and not q.logical_blocks
    assert pipe.usage(q.now)==weights and not any(pipe.written)
    assert not any(any(m.kv.blocks) for m in pipe._projected)


def test_retry_progress_and_preemption():
    e = create(work(1,5,4),options())
    e.reset()
    pipe,q = e.pipe,e.scheduler
    weights = pipe.used
    pipe.submit(pipe.next_rows(),[0]*9)
    with pytest.raises(ValueError):
        pipe.preempt("0")
    row = pipe.next_rows()
    assert row[0].history==5
    # No jobs have been submitted since observing the next candidate.
    pipe.preempt("0")
    assert pipe.used==weights and q.history["0"]==5
    part = pipe.next_rows()
    assert part==[Row("0",0,5,False)]
    pipe.submit(part,[1]*9)
    assert pipe.next_rows()==row
    assert q.history["0"]==5 and q.scheduled["0"]==5
    while part := pipe.next_rows():
        pipe.submit(part,[1]*9)
    assert len(q.results)==1 and q.results[0]["outputs"]==4
    assert pipe.used==weights


@pytest.mark.parametrize("p",[8,128])
@pytest.mark.parametrize("variant",["C7","C9"])
def test_fixed_actions_and_causal_busy(p,variant):
    e = create(work(16,p,17),options(),variant,denominator=7.)
    obs,_ = e.reset(options={"record":True})
    assert len(obs)==int(variant[1:])+1 and e.action_space.shape==(9,)
    ret = 0
    done = False
    windows = []
    while not done:
        bits = [len(windows)%2]*9
        obs,r,done,_,info = e.step(bits)
        seg = info["segment"]
        ret += r
        assert np.all((0<=obs[:2]) & (obs[:2]<=1))
        assert -ret == pytest.approx(e.elapsed_s/7)
        if variant=="C9":
            np.testing.assert_allclose(obs[7:9],np.divide(e.pipe.used,e.pipe.capacity),rtol=1e-6)
        assert seg["action"]==tuple(bits)
        events = e.pipe.history[seg["first"]:seg["first"]+seg["submitted"]]
        assert all(j["action"]==tuple(bits) for j in events)
        windows.append((seg,obs))
    assert not e.scheduler.flights and not e.pipe.events
    assert e.decode_decisions==8 and e.prefill_decisions==1
    assert all(x["progress"]==2 for x,_ in windows[1:])
    if p==8:
        assert all(len(j["rows"])==16 for j in e.pipe.history)
        assert len(e.pipe.history)==17 and e.scheduler.peak_flights==1
    else:
        assert windows[1][0]["inflight"]==3
        assert windows[1][1][1]>0  # Prefill NPU work continues during the PIM segment.
    actual = np.sum([obs[:2].astype(float)*(d["stop_us"]-d["start_us"]) for d,obs in windows],axis=0)
    np.testing.assert_allclose(actual/e.now,e.metrics()["busy"],rtol=1e-6)
    assert ret == pytest.approx(-e.elapsed_s/7)
    assert not any(e.pipe.written)


def test_staggered_queue_and_fixed_plan():
    w = irregular("405b",True)
    s = options()
    pd = replay(w,s,"pd",record=True)
    plan = [j["rows"] for j in pd["events"]]
    same = replay(w,s,"phase",record=True,plan=plan,denominator=pd["latency_s"])
    assert same["latency_s"]==pytest.approx(pd["latency_s"])
    assert [j["rows"] for j in same["events"]]==plan
    for j in same["events"]:
        assert all(w["requests"][int(r.request_id)]["arrival_ms"]*1000<=j["submit"] for r in j["rows"])
    e = create(w,s)
    obs,_=e.reset()
    assert np.expm1(obs[5])==pytest.approx(2)
    e.step([0]*9)
    for r in e.rows:
        assert r.history<=e.scheduler.scheduled[r.request_id]
    while e.rows:
        e.step([0]*9)
    assert all(seg["progress"]<=seg["interval"] for seg in e.decision_log if seg["decode"])
    assert len(e.scheduler.results)==8


def test_16_slots_and_per_stage_bound():
    s=options()
    e=create(work(16,128,2),s)
    e.reset()
    p=e.pipe
    for i in range(4):
        p.submit(p.next_rows(),[0]*9)
    assert p.q.peak_running==16 and p.q.peak_flights==4
    assert len(p.q.logical_blocks)==16
    before=p.usage(p.q.now)
    p._projected[0].capacity[0]=before[0][0]
    p._event(p.q.now,0,[1,0])
    from dops_sb3.serving.memory_manager import CapacityError
    with pytest.raises(CapacityError,match="Stage 0"):
        p.usage(p.q.now)


def test_fixed_baselines_reject_wave_and_old_artifacts():
    from dops_sb3.serving.env import check_pipeline_baselines, serving_baselines
    from dops_sb3.serving.pp_replay import EVALUATORS
    s = options()
    w = work(4,4,3)
    reference = replay(w,s,"pd")
    base = {"sample":serving_baselines(EVALUATORS["123b"],w,s)}
    pd = base["sample"]["prefill_npu_decode_pim"]
    assert pd["latency_s"] == pytest.approx(reference["latency_s"])
    assert pd["reward"] == -1
    check_pipeline_baselines(base,s)
    for wrong in [options("wave"),dict(s,pipeline=dict(s["pipeline"],submit=4))]:
        with pytest.raises(ValueError,match="Regenerate"):
            check_pipeline_baselines(base,wrong)
    assert pd.pop("pd_execution")=="same_batch"
    with pytest.raises(ValueError,match="Regenerate"):
        check_pipeline_baselines(base,s)
    pd.update(pd_execution="same_batch",phase_split=True)
    with pytest.raises(ValueError,match="Regenerate"):
        check_pipeline_baselines(base,s)
    del pd["scheduler"]
    with pytest.raises(ValueError,match="Regenerate"):
        check_pipeline_baselines(base,s)


def test_d256_frequency_without_drain():
    e = create(work(16,128,256),options(),"C7",denominator=150.)
    e.reset()
    reward = 0.
    while e.rows:
        _,r,*_ = e.step([0]*9)
        reward += r
    assert (e.prefill_decisions,e.decode_decisions)==(1,16)
    assert [s["progress"] for s in e.decision_log[1:]]==[16]*15+[15]
    assert all(s["inflight"]==3 for s in e.decision_log[1:])
    assert reward == pytest.approx(-e.elapsed_s/150.)
    assert e.scheduler.issued == 1024 and not e.scheduler.flights


def test_native_mixed_pd_one_slot_one_handoff():
    w = work(16,256,4)
    e = create(w,options())
    e.reset(options={"pd":True,"record":True})
    mixed = []
    while e.rows:
        rows = e.rows
        dec = e.scheduler.decode(rows)
        t = e.scheduler.issued
        e.pipe.submit(rows,[0]*9)
        job = e.scheduler.flights[-1]
        assert job.rows==rows and e.scheduler.issued==t+1
        tl = job.timeline
        assert len(tl.spans)==4 and len(tl.links)==3
        assert tl.bytes["pipeline"]==3*2*12288*sum(r.tokens for r in rows)
        if 0<len(dec)<len(rows):
            assert job.action is None
            assert all(npu>0 and pim>0 for npu,pim in tl.compute_us)
            assert any(sum(pair)/6>0 for pair in tl.compute_us)
            mixed.append([r.tokens for r in rows])
        else:
            assert job.action==(int(bool(dec)),)*9
        e._next_job()
    assert [1,1,1,1,128,128,128,124] in mixed
    assert not e.scheduler.flights and not e.pipe.events
    plan = [j["rows"] for j in e.pipe.history]
    fixed = replay(w,options(),"mixed",record=True,denominator=e.elapsed_s)
    assert [j["rows"] for j in fixed["events"]]==plan
    assert fixed["microbatches"]==len(plan)
    assert not any(e.pipe.written)
    assert e.scheduler.peak_flights==4
    for c in ("C7","C9"):
        policy = create(w,options(),c,e.elapsed_s)
        policy.reset()
        reward = 0.
        while policy.rows:
            obs,r,done,_,_ = policy.step([0]*9)
            reward += r
            assert -reward==pytest.approx(policy.elapsed_s/e.elapsed_s)
        assert done and reward==pytest.approx(-policy.elapsed_s/e.elapsed_s)


def test_dynamic_slot_limit_and_unreleased_requests():
    q = BatchQueue([Request(str(i),0,1,2) for i in range(20)],options())
    while part := q.next_rows(lambda *_:None):
        if not q.decode(part) and any(int(r.request_id)>=16 for r in part):
            assert len(q.results)>=4
        q.submit(part,lambda rows,now,dec:SimpleNamespace(rows=rows,end=now+4))
        assert len(q.running)<=16
    assert len(q.results)==20 and not q.logical_blocks


def test_pp4_mixed_refresh_keeps_flights_and_time():
    w = work(8,512,24)
    env = create(w, options(), variant="C9_plus2", denominator=3.)
    env.mixed_refresh = True
    obs = env.reset(options={"record":True})[0]
    reward = 0.
    while env.rows:
        p,d = env._batch_composition()
        np.testing.assert_allclose(obs[-3:-1], np.log1p([p,d]))
        obs,r,_,_,info = env.step([0]*9)
        reward += r
        assert info["submitted_batch"] == (p,d)
        seg = info["segment"]
        events = env.pipe.history[seg["first"]:seg["first"]+seg["submitted"]]
        assert events and all((e["phase"]=="mixed") == bool(p and d) for e in events)
        if p and d:
            assert len(events) <= 8
    assert info["mixed_decisions"] > 0 and info["mixed_enter"] > 0
    assert any(s["inflight"] for s in env.decision_log if s["trigger"]=="mixed_enter")
    assert not env.scheduler.flights and reward == pytest.approx(-env.elapsed_s/3)
    old = create(w, options())
    old.reset()
    while old.rows:
        old.step([0]*9)
    assert old.elapsed_s == env.elapsed_s and old.scheduler.issued == env.scheduler.issued
