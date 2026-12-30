"""Het-Infer 的 Switch、计算和归约时间线，支持 1N4P 和 4N4P，单位 μs。"""
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    npus: tuple
    pims: tuple
    npu_bytes: int
    pim_bytes: int
    bandwidth: float
    launch: float
    stages: int = 1
    layers_per_stage: int = 0
    embedding_bytes: int = 0
    microbatches: int = 1

    @classmethod
    def from_evaluator(cls, ev):
        hw = ev.config["hardware"]
        devices = ev.initial.scheduler.cluster.devices
        c = ev.compiler
        capacities = [int(devices[d].mem_capacity_GB * 2**30 * hw["runtime_capacity_ratio"])
                      for d in (c.npus[0], c.pims[0])]
        pp = ev.config.get("pipeline", {})
        embedding = 2*ev.shape.dim*ev.shape.vocab_size if pp else 0
        return cls(c.npus, c.pims, *capacities, hw["link_bw_GBs"], hw["link_defaults"]["latency_us"],
                   pp.get("stages", 1), pp.get("layers_per_stage", 0), embedding,
                   pp.get("microbatches", pp.get("stages", 1)))

    def devices(self, side):
        return self.pims if side else self.npus

    @property
    def npu_tp(self):
        return len(self.npus)

    @property
    def tp(self):
        return len(self.pims)


class Timeline:
    def __init__(self, hw, start=0, *, shared=None):
        self.hw = hw
        self.start = self.fence = start
        self.compute = dict.fromkeys(hw.npus + hw.pims, start)
        self.tx, self.rx = {}, {}
        self.busy, self.bytes = Counter(), Counter()
        self.completions = []
        self.spans = []
        if shared is not None:
            self.clocks = shared.clocks
            self.link_tx, self.link_rx = shared.link_tx, shared.link_rx
        elif hw.stages > 1:
            self.clocks = [(self.compute.copy(), {}, {}) for _ in range(hw.stages)]
            self.link_tx, self.link_rx = {}, {}

    def enter_stage(self, stage, arrival):
        # 取上游传输完成与本段上一微批释放设备两者中较晚的时间。发送端口独立排队。
        self.stage = stage
        self.compute, self.tx, self.rx = self.clocks[stage]
        self.fence = arrival
        self.stage_start = self.fence = self.end

    def leave_stage(self):
        self.spans.append(dict(microbatch=len(self.completions), stage=self.stage,
                               start_us=self.stage_start, end_us=self.end))

    def handoff(self, size, ready):
        self.leave_stage()
        next_stage = self.stage + 1
        arrival = self.transfer(f"stage{self.stage}", f"stage{next_stage}", size, ready, "pipeline")
        self.enter_stage(next_stage, arrival)
        return self.fence

    @property
    def end(self):
        return max(self.fence, *self.compute.values(), *self.tx.values())

    def transfer(self, src, dst, size, ready, kind):
        if not size or src == dst:
            return ready
        tx, rx = (self.link_tx, self.link_rx) if kind == "pipeline" else (self.tx, self.rx)
        begin = max(ready, self.fence, tx.get(src, self.start), rx.get(dst, self.start))
        end = begin + self.hw.launch + size / (1000 * self.hw.bandwidth)
        tx[src] = rx[dst] = end
        self.bytes[kind] += size
        return end

    def move(self, src, dst, size, ready, kind, *, split=True):
        if src == dst or not size:
            return ready
        sources, targets = self.hw.devices(src), self.hw.devices(dst)
        # 完整副本只需每个目标各收一份。分片张量按 rank 直连，单 NPU 时共用端口。
        count = self.hw.tp if split else len(targets)
        per = size // count if split else size
        return max(self.transfer(sources[i % len(sources)], targets[i % len(targets)],
                                 per, ready, kind) for i in range(count))

    def run(self, device, ready, duration):
        end = max(ready, self.compute[device], self.fence) + duration
        self.compute[device] = end
        self.busy[device] += duration
        return end

    def reduce(self, size, ready, side):
        ranks = self.hw.devices(side)
        for _ in range(2*(len(ranks)-1)):
            ready = max(self.transfer(rank, ranks[(i+1) % len(ranks)], size//len(ranks),
                                      ready, "all_reduce") for i, rank in enumerate(ranks))
        return ready
