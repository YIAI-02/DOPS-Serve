"""用原版 BifocalScheduler.schedule 对照逐节点设备和提交序列。"""
import ctypes as ct
import io
import random
import sys

import numpy as np

from ..execution import ROOT, SCALE_MODELS, make_evaluator
from .bifocal_inputs import hardware_file
from .bifocal import RANDOMS, dataset, simulate

sys.path.insert(0, str(ROOT / "backend/src"))
import config
from scheduler import BifocalScheduler
from scheduler import scheduler_bifocal, scheduler_common

KNOBS = {
    "h": "SCHED_JOINT_LK_H",
    "gamma": "SCHED_JOINT_LK_GAMMA",
    "lambda": "SCHED_JOINT_LK_CONSIST_LAMBDA",
    "plan_hint_max": "SCHED_JOINT_LK_PLAN_HINT_MAX",
    "eta": "SCHED_WEIGHT_BIAS_ETA",
}


class Original(BifocalScheduler):
    """只接入 Serving 有效行、分片缓存和时间线，沿用后端排序与打分。"""

    def attach(self, lib, meta, nodes, profile):
        self.lib = lib
        self.positions = {x:i for i,x in enumerate(meta["ids"])}
        self.devices = {x:i for i,x in enumerate(meta["devices"]) if x is not None}
        self.devices[self.cost.get_host_device().name] = 8
        self.profile = profile[:108].reshape(4,27)
        self.cols = {x:nodes[i,1] for x,i in self.positions.items()}
        # begin 使用相对于本次 forward 的设备时钟，缓存沿轨迹保留。
        self.avail = dict.fromkeys(self.avail, 0.)
        self._rng = random.Random(0)
        self.stats = None
        self.cost.estimate_activation_bytes = self.activation

    def activation(self, node, *args, **kwargs):
        j = self.cols[node.id]
        return int(self.profile[2,j]), int(self.profile[3,j])

    def _preferred_kv_write_device(self, g, nid):
        # Serving 的 KV 就地追加，缺页时迁移。写标记与生产者同设备。
        return self.cluster.devices[self._node_placement[g.pred[nid][0]]]

    def _node_allowed_on(self, node, dev):
        if node.name in ("K_write", "V_write"):
            src = node.id.replace("_write_", "_")
            if src in self._node_placement:
                return dev.name == self._node_placement[src]
        return super()._node_allowed_on(node, dev)

    def _earliest_finish_on_device(self, g, nid, dev, label, phase, commit):
        i = self.positions[nid]
        d = self.devices[dev.name]
        if not commit:
            self.trials += 1
        t = self.lib.event(i, d, int(commit)) * 1e-6
        if commit:
            self._node_placement[nid] = dev.name
            self._node_finish_time[nid] = t
            for name in self.avail:
                self.avail[name] = self.lib.clock_us(self.devices[name])*1e-6
        return t, t

    def _after_commit_consume_predecessors(self, g, nid):
        # live tensor 和 KV 由 event 按节点提交。
        pass

    def _weighted_compute_time(self, node, dev, *args, **kwargs):
        return float(self.profile[self.devices[dev.name]//4,self.cols[node.id]])*1e-6

    def _weight_service_profile_no_contention(self, node, dev, **kwargs):
        return {"total_s":self.lib.price(self.positions[node.id],self.devices[dev.name])*1e-6}

    def _decode_weight_service_profile(self, node, dev, **kwargs):
        return dict(warm_weight=self._weighted_compute_time(node,dev),
                    current_weight=self._weight_service_profile_no_contention(node,dev)["total_s"])


def bifocal_evaluator(params, batch, prompt_length, reservation, environment, model_variant):
    # 后端通过 from-import 读取常量；同一 worker 的每次试验都更新实际使用的模块。
    for module in (config, scheduler_common, scheduler_bifocal):
        module.SCHED_JOINT_LK_ENABLE = True
        for name, field in KNOBS.items():
            setattr(module, field, params[name])
    workload = dict(batch=batch, prefill_len=prompt_length, decode_len=reservation)
    evaluator = make_evaluator(model_variant, environment=environment, workload=workload)
    base = evaluator.initial.scheduler
    scheduler = Original(base.cluster, base.cost, base.label, batch=batch,
                         seq_len=prompt_length, buffer=base.buffer, rand_seed=0)
    scheduler.reset_state()
    scheduler.rank_first_decode = params.get("rank_first_decode", False)
    scheduler.set_storage_format_map(dict(base.storage_fmt_map))
    evaluator.initial.scheduler = scheduler
    return evaluator


def original_step(lib, ev, meta, nodes, profile, row, ptr, length, params):
    sc = ev.initial.scheduler
    # profile 是已经选出的单行。不能让 begin 再按旧表索引偏移一次。
    step = row.copy()
    step[0] = 0
    lib.begin(profile.ctypes.data,step.ctypes.data,ptr)
    sc.attach(lib,meta,nodes,profile)
    sc.batch = int(row[1])
    sc.seq_len = int(max(row[8:6+3*sc.batch:3]))+1
    sc.set_decode_context(cur_token_idx=0, total_decode_tokens=length-1-int(min(row[8:6+3*sc.batch:3])),
                          cfg={"decode_amort_alpha":params["amort_alpha"]})
    sc.schedule(ev.compiler.dag,"decode" if row[2] else "prefill")
    lib.finish()


def original(directory, case, params, *, engine="native", record=None, indices=None):
    """默认全程走 Python 原版打分。仅抽查时才用批量核推进未指定的步骤。"""
    s,m,b,p,d = case
    ev = bifocal_evaluator(params, b, p, d, hardware_file(directory, s, m), m if m in SCALE_MODELS else "qwen3-" + m)
    sc = ev.initial.scheduler
    sc.trials = 0

    def run(lib, meta, steps, nodes, table, params, plan):
        lib.begin.argtypes = [ct.c_void_p]*3
        lib.begin.restype = lib.finish.restype = None
        for f in (lib.event,lib.price,lib.clock_us,lib.rank_us):
            f.restype = ct.c_double
        cfg = np.array([params[x] for x in ("h","gamma","amort_alpha","fixed_prefill","rank_first_decode")]+[d,p],dtype=float)
        n = len(steps)
        chosen = range(n) if indices is None else sorted(indices)
        for j in chosen:
            assert not (params["fixed_prefill"] and not steps[j,2])
        start = 0
        for j in [*chosen,n]:
            if start<j:
                lib.run(table.ctypes.data,steps[start:].ctypes.data,j-start,cfg.ctypes.data,
                        RANDOMS.ctypes.data,plan[start:].ctypes.data if plan is not None else None)
            if j==n:
                break
            row = steps[j]
            original_step(lib,ev,meta,nodes,table[row[0]],row,plan[j].ctypes.data if plan is not None else None,p+d,params)
            start=j+1

    result = simulate(directory,case,params,engine=engine,record=record,reference=run)
    result["scores"] += sc.trials
    return result


def compare(directory, case, params, indices, *, engine="native"):
    meta, _, _, nodes, _ = dataset(directory,*case[:2])
    stream = io.BytesIO()
    a = simulate(directory,case,params,engine=engine,record=stream)
    stream.seek(0)
    fast = np.load(stream)
    stream = io.BytesIO()
    b = original(directory,case,params,engine=engine,record=stream,indices=indices)
    stream.seek(0)
    ref = np.load(stream)
    diff = np.argwhere(fast!=ref)
    if len(diff):
        j,k = map(int,diff[0])
        def desc(x):
            return meta["ids"][x>>4],meta["devices"][x&15]
        raise AssertionError((case,j,k,desc(fast[j,k]),desc(ref[j,k]),len(diff)))
    for key in ("latency_s","weight_B","kv_B","peaks","op_counts","commits"):
        assert a[key]==b[key],key
    return len(indices)*len(nodes)
