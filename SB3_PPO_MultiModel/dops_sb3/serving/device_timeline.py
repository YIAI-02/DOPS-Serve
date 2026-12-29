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
                   pp.get("stages", 1), pp.get("layers_per_stage", 0), embedding)

    def devices(self, side):
        return self.pims if side else self.npus

    @property
    def npu_tp(self):
        return len(self.npus)

    @property
    def tp(self):
        return len(self.pims)


class Timeline:
    def __init__(self, hw, start=0):
        self.hw = hw
        self.start = self.fence = start
        self.compute = dict.fromkeys(hw.npus + hw.pims, start)
        self.tx, self.rx = {}, {}
        self.busy, self.bytes = Counter(), Counter()

    @property
    def end(self):
        return max(self.fence, *self.compute.values(), *self.tx.values())

    def transfer(self, src, dst, size, ready, kind):
        if not size or src == dst:
            return ready
        begin = max(ready, self.fence, self.tx.get(src, self.start), self.rx.get(dst, self.start))
        end = begin + self.hw.launch + size / (1000 * self.hw.bandwidth)
        self.tx[src] = self.rx[dst] = end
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
