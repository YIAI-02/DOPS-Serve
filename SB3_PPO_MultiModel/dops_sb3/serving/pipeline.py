"""Discrete-event PP on the existing operator DAG. All times are microseconds."""
from collections import Counter
from dataclasses import dataclass
from heapq import heappush, heappop

from .device_timeline import Timeline
from .memory_manager import MemoryManager, CapacityError
from .batch_queue import BatchQueue
from .native_pipeline import NativePipeline


@dataclass
class Flight:
    rows: list
    action: tuple | None
    end: float
    timeline: object


class JobTimeline(Timeline):
    """Keep the device clocks across calls, but own only this submission's events."""
    def __init__(self, clocks, now):
        super().__init__(clocks.hw, now, shared=clocks)
        self.intervals = [[], []]
        self.links = []
        self.compute_us = [[0., 0.] for _ in self.clocks]
        self.enter_stage(0, now)

    def run(self, device, ready, duration):
        end = super().run(device, ready, duration)
        side = int(device in self.hw.pims)
        self.compute_us[self.stage][side] += duration
        if duration:
            self.intervals[side].append((end-duration, end))
        return end

    def handoff(self, size, ready):
        stage = self.stage
        start = max(ready, self.link_tx.get(f"stage{stage}",self.start),
                    self.link_rx.get(f"stage{stage+1}",self.start))
        ready_next = super().handoff(size, ready)
        self.links.append((start,self.link_tx[f"stage{stage}"],size))
        return ready_next


def partition(template):
    """Materialize per-rank ownership once. No eviction is needed under the scale bound."""
    hw = template.hw
    devices = [MemoryManager(hw) for _ in range(hw.stages)]
    for j,m in enumerate(devices):
        m.capacity = [hw.npu_bytes,hw.pim_bytes]
        if j:
            m.used = [0,0]
    for side,cache in enumerate(template.weights.entries):
        for key,size in cache.items():
            stage = hw.stages-1 if key[0]<0 else key[0]//hw.layers_per_stage
            devices[stage].weights.entries[side][key] = size
            devices[stage].used[side] += size
    for m in devices:
        m.peak = m.used.copy()
        if any(u>c for u,c in zip(m.used,m.capacity)):
            raise CapacityError("Weights exceed stage capacity")
    return devices


class Pipeline:
    """In-order, independent stages. Only completed requests are visible to policy history."""
    def __init__(self, forward, template, trace, serving, *, pd=False, plan=None, record=False, native=None):
        self.forward, self.hw = forward, forward.hw
        self.q = BatchQueue(trace,serving,pd=pd,plan=plan)
        self.pd = pd
        self.clocks = Timeline(self.hw,self.q.origin)
        # 私有预排只供同段后继使用。各段按 FIFO 执行，后继不可能先读到尚未写完的 KV。
        # 对外按段开始、结束和 DMA 事件投影物理占用，绝不直接返回预排后的 used。
        self._projected = partition(template)
        self.native = (NativePipeline.create(native, forward, serving, self._projected)
                       if native and not pd else None)
        self.capacity = [self.hw.npu_bytes*self.hw.stages, self.hw.pim_bytes*self.hw.stages]
        self.peak = [m.used.copy() for m in self._projected]
        self.physical = [m.used.copy() for m in self._projected]
        self.written = [{} for _ in self._projected]
        self.events, self.serial = [], 0
        self.completed = [0.,0.]
        self.by_stage = [[0.,0.] for _ in self._projected]
        self.occupied = [0.]*self.hw.stages
        self.first = [None]*self.hw.stages
        self.last = [self.q.origin]*self.hw.stages
        self.traffic, self.shapes = Counter(), Counter()
        self.link_us = self.link_queue_us = self.stage_wait_us = 0.
        self.history = [] if record else None
        self.profiles = {}

    def next_rows(self):
        selected = self.q.next_rows(self._retire)
        self._commit_until(self.q.now)
        return selected

    def _check(self, j, used):
        for side, value in enumerate(used):
            if value>self._projected[j].capacity[side]:
                raise CapacityError(f"Stage {j} side {side} needs {value} bytes per rank")
            self.peak[j][side] = max(self.peak[j][side], value)

    def _event(self, at, j, sizes, rows=()):
        self.serial += 1
        heappush(self.events,(at,self.serial,j,sizes,rows))

    def _commit_until(self, now):
        # 同一段 FIFO。只有越过实际事件时刻，物理分配、工作区及已写前缀才可见。
        while self.events and self.events[0][0] <= now:
            _,_,j,delta,rows = heappop(self.events)
            used = self.physical[j]
            for side in (0,1):
                used[side] += delta[side]
            self._check(j,used)
            for r in rows:
                self.written[j][r.request_id] = r.history+r.tokens

    def usage(self, now):
        if now != self.q.now:
            raise ValueError("Only the current event time is observable")
        self._commit_until(now)
        return [pair.copy() for pair in self.physical]

    @property
    def used(self):
        return [sum(values) for values in zip(*self.usage(self.q.now))]

    def busy_until_now(self):
        # 完成事件整笔结算。在途任务只计已经经过的算子区间，且不重复除以 TP。
        now = self.q.now
        totals = self.completed.copy()
        for job in self.q.flights:
            for side,intervals in enumerate(job.timeline.intervals):
                totals[side] += sum(min(stop,now)-start for start,stop in intervals if start<now)
        return totals

    def _run(self, rows, now, decode):
        f = self.forward
        tl = JobTimeline(self.clocks, now)
        before = [m.used.copy() for m in self._projected]
        arena, buf = [0,0], [0,0]
        mixed_pd = self.pd and 0 < len(decode) < len(rows)
        if mixed_pd:
            # 同一调度批次、同一次入队。两个子集从相同的段入口时间出发，共享各端口。
            # 先预排 Decode 的 KV 补齐，接着让 Prefill 使用空闲的 NPU 计算资源。
            parts = [([r for r in rows if (r.request_id in decode)==bool(side)],(side,)*9)
                     for side in (1,0)]
        else:
            bits = (int(bool(decode)),)*9 if self.pd else self.action
            parts = [(rows,bits)]
        lanes = []
        for part,bits in parts:
            for side,size in f.workspace(part,bits):
                arena[side] = size
            buf[bits[-1]] += 2*f.shape.dim*sum(r.tokens for r in part)
            dec = decode.intersection(r.request_id for r in part)
            shape = tuple((r.tokens,r.history,r.request_id in dec) for r in part)
            if shape not in self.profiles:
                if len(self.profiles) >= 16:
                    self.profiles.clear()
                self.profiles[shape] = f.profile(part,dec)
            lanes.append((part,bits,dec,self.profiles[shape]))
        if mixed_pd:
            for j,mem in enumerate(self._projected):
                for part,bits,dec,profile in lanes:
                    f._execute(part,bits,mem,tl.fence,dec,tl,profile,stage_only=True)
                if j+1 < self.hw.stages:
                    tl.handoff(sum(buf),tl.end)
        elif self.native is not None:
            self.native.execute(rows, bits, decode, tl, lanes[0][-1])
        else:
            f._execute(rows,bits,self._projected[0],tl.fence,decode,tl,lanes[0][-1],stages=self._projected)
        tl.leave_stage()
        for j,mem in enumerate(self._projected):
            span = tl.spans[j]
            delta = [u-b+w for u,b,w in zip(mem.used,before[j],arena)]
            self._event(span["start_us"],j,delta)
            self._event(span["end_us"],j,[-v for v in arena],rows)
            if j:
                tx,rx,_ = tl.links[j-1]
                for rank,start,end in ((j-1,tl.spans[j-1]["end_us"],rx),(j,tx,span["start_us"])):
                    self._event(start,rank,buf)
                    self._event(end,rank,[-v for v in buf])
        return Flight(rows,None if mixed_pd else bits,tl.end,tl)

    def submit(self, rows, bits):
        self.action = tuple(int(x) for x in bits)
        if not self.q.submit(rows,self._run):
            return False
        self._commit_until(self.q.now)
        job = self.q.flights[-1]
        tl = job.timeline
        dec = self.q.decode(rows)
        phase = "prefill" if not dec else "decode" if len(dec)==len(rows) else "mixed"
        self.shapes[phase,len(rows),sum(r.tokens for r in rows)] += 1
        if self.history is not None:
            self.history.append(dict(pd=self.pd,decode_ids=sorted(dec),index=self.q.issued-1,submit=self.q.now,end=job.end,
                         rows=rows,phase=phase,action=job.action,spans=tl.spans,links=tl.links))
        return True

    def _retire(self, job, freed):
        self._commit_until(job.end)
        tl = job.timeline
        self.traffic.update(tl.bytes)
        for j,span in enumerate(tl.spans):
            a,b = span["start_us"],span["end_us"]
            if self.first[j] is None:
                self.first[j] = a
            self.last[j] = b
            self.occupied[j] += b-a
            for side in (0,1):
                self.completed[side] += tl.compute_us[j][side]
                self.by_stage[j][side] += tl.compute_us[j][side]
            if j:
                tx,rx,_ = tl.links[j-1]
                self.link_us += rx-tx
                self.link_queue_us += tx-tl.spans[j-1]["end_us"]
                self.stage_wait_us += a-rx
        if freed:
            self.release(freed)

    def release(self, ids):
        if not ids:
            return
        for j,m in enumerate(self._projected):
            before = m.used.copy()
            m.finish(ids)
            for side in (0,1):
                self.physical[j][side] -= before[side]-m.used[side]
            for k in ids:
                self.written[j].pop(k,None)

    def cancel(self, rid):
        self.release(self.q.cancel(rid))

    def preempt(self, rid):
        self.q.preempt(rid)
        self.release({rid})

    def metrics(self):
        q,hw = self.q,self.hw
        total = q.now-q.origin
        rates = [[x / (total*len(hw.devices(side))) for side,x in enumerate(pair)] for pair in self.by_stage]
        return dict(microbatches=q.issued, peak_inflight=q.peak_flights, max_active=q.peak_running,
                    empty_polls=q.empty, wait_us=dict(q.idle), stage_busy=rates,
                    busy=[sum(xs)/hw.stages for xs in zip(*rates)],
                    stage_occupied=[t/total for t in self.occupied],
                    bubble=1-sum(self.occupied)/(total*hw.stages),
                    fill_us=self.first[-1]-q.origin, drain_us=q.now-self.last[0],
                    pp_dma_us=self.link_us, pp_queue_us=self.link_queue_us, stage_wait_us=self.stage_wait_us,
                    peak_per_stage=self.peak,
                    shapes=[[phase,n,tokens,count] for (phase,n,tokens),count in self.shapes.items()])
