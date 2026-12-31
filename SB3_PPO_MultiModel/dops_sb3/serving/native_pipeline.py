"""PP4 TP2/TP4 execution for layer-shared PPO actions and warm resident weights."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import struct

import numpy as np

from .batch_queue import NATIVE

D, I, Int, Ptr = ct.c_double, ct.c_int64, ct.c_int, ct.c_void_p


class State(ct.Structure):
    _fields_ = [("comp", D*6), ("tx", D*6), ("rx", D*6), ("busy", D*6),
                ("total", D*2), ("fence", D), ("launch", D), ("denom", D),
                ("interval", Ptr*2), ("count", I*2), ("bytes", I*5)]


@lru_cache
def kernel(path):
    stage = ct.CDLL(path).pp_stage
    stage.argtypes = [ct.POINTER(State), Ptr, Ptr, Ptr, Int, Int, Int, Int,
                      I, I, I, I, I, I, I, D]
    stage.restype = D
    return stage


class Intervals:
    """在途区间按原来的顺序迭代，保留跨决策窗口的忙率截断和浮点加法顺序。"""
    def __init__(self, capacity):
        self.data = np.empty((capacity, 2), dtype=np.float64)
        self.n = 0

    def __iter__(self):
        return struct.iter_unpack("dd", self.data[:self.n])


class MissingBytes:
    # KVCache.ensure 仍按有效行计算缺失量。传输由段内核在每层的依赖满足后执行。
    @staticmethod
    def move(src, dst, size, ready, kind):
        return size


def weight_delta(mem, first, stop, layers, outputs, action):
    """同一访问序列再次执行时，LRU 顺序不变。切换动作时按原执行顺序刷新。"""
    q, k, v, _, _, o, w1, w3, w2 = action
    counts = Counter()

    def touch(layer, side, op):
        mem.weights.entries[side].move_to_end((layer, op))
        for device in mem.hw.devices(side):
            counts[device, op, "hits"] += 1

    for layer in range(first, stop):
        touch(layer, w2 if layer else q, "ATTN_NORM")
        touch(layer, q, "Q")
        touch(layer, k, "K")
        touch(layer, v, "V")
        touch(layer, o, "O")
        if layer+1 < layers or outputs:
            touch(layer, o, "FFN_NORM")
            touch(layer, w3, "W3")
            touch(layer, w1, "W1")
            touch(layer, w2, "W2")
    if stop == layers and outputs:
        touch(-1, w2, "FINAL_NORM")
        touch(-1, w2, "LM_HEAD")
    return sum(counts.values()), counts


def timings(f, rows, action, decode, profile, n, outputs):
    """所有算子时间仍由原 Fast Model 计算，段内各层共用一次查询的结果。"""
    q, k, v, x, y, o, w1, w3, w2 = action

    def us(op, side, m, row=None):
        return profile(op, side, m, row)[0]

    def extra(op, side, m):
        return f.measured_us(op, side, m) * (f.hw.tp // len(f.hw.devices(side)))

    def ffn(m):
        if not m:
            return [0.]*8
        return [us("Add", o, m), us("LN", o, m), us("W3", w3, m), us("W1", w1, m),
                us("SwiGLU", w1, m), us("W2", w2, m), extra("Reduce", w2, m), us("Add", w2, m)]

    # 顺序匹配 pp4_kernel.c 的 Times 和 Attention。最后一层只为输出行执行 FFN。
    regular = ffn(n)
    times = (D*27)(us("LN", 0, n), us("LN", 1, n), us("Q", q, n), extra("Q_norm_rope", q, n),
                   us("K", k, n), extra("K_norm_rope", k, n), us("V", v, n), us("O", o, n),
                   extra("Reduce", o, n), *regular, *(regular if n == outputs else ffn(outputs)),
                   us("LN", w2, outputs) if outputs else 0., us("LM_HEAD", w2, outputs) if outputs else 0.)
    attention = []
    for r in rows:
        shape = r.tokens, r.history, r.request_id in decode
        attention.extend((us("QK", x, n, shape), us("Softmax", x, n, shape), us("SV", y, n, shape),
                          2*f.shape.n_heads*r.tokens*(r.history+r.tokens)))
    return times, (D*len(attention))(*attention)


class NativePipeline:
    @classmethod
    def create(cls, path, f, serving, stages):
        hw = f.hw
        # 仅在 Forward.validate_pipeline 已校验容量、全部权重双侧驻留时合并 KV。
        if (serving != NATIVE or (hw.stages, hw.npu_tp, hw.tp) != (4, 2, 4)
                or not f.per_request or not f.cycles or f.qk_norm):
            return None
        layers = f.shape.layer_num
        ranges = [(j*hw.layers_per_stage, min((j+1)*hw.layers_per_stage, layers)) for j in range(4)]
        for mem, (first, stop) in zip(stages, ranges):
            expected = 9*(stop-first) + (2 if stop == layers else 0)
            if any(len(side) != expected for side in mem.weights.entries):
                return None
        return cls(path, f, stages, ranges)

    def __init__(self, path, f, stages, ranges):
        self.stage = kernel(path)
        self.forward, self.stages, self.ranges = f, stages, ranges
        self.devices = f.hw.npus + f.hw.pims
        self.last = [None]*len(stages)
        self.hits = [None]*len(stages)
        for mem, (first, stop) in zip(stages, ranges):
            # 同一段共享每条请求的掩码。每个物理块仍须为段内的全部层预留空间。
            mem.kv_layers = stop-first
            mem.kv.block_size = [size*mem.kv_layers for size in mem.kv.block_size]

    def execute(self, rows, action, decode, tl, profile):
        if len(action) != 9 or any(x not in (0, 1) for x in action):
            raise ValueError("Expected nine binary placement decisions")
        f = self.forward
        hw, s = f.hw, f.shape
        _, k, v, qk, sv, *_ = action
        n = sum(r.tokens for r in rows)
        outputs = sum(r.output for r in rows)
        width = s.n_heads*s.head_dim
        times, attention = timings(f, rows, action, decode, profile, n, outputs)
        bits = (Int*9)(*action)
        t = State()
        t.launch, t.denom = hw.launch, 1000*hw.bandwidth
        # 每侧最多 4 个 rank。每层 16 个固定算子、每请求 3 个算子，另有两个末段算子。
        capacity = hw.tp*(s.layer_num*(16+3*len(rows))+2)
        tl.intervals = [Intervals(capacity), Intervals(capacity)]
        for side, intervals in enumerate(tl.intervals):
            t.interval[side] = intervals.data.ctypes.data

        residual = tl.fence
        for j, (mem, (first, stop)) in enumerate(zip(self.stages, self.ranges)):
            mem.kv.append(k, first, "K", rows, tl)
            kb = mem.kv.ensure(qk, first, "K", rows, 0, MissingBytes)
            mem.kv.append(v, first, "V", rows, tl)
            vb = mem.kv.ensure(sv, first, "V", rows, 0, MissingBytes)
            mem.kv.unpin()
            key = (action, bool(outputs))
            if self.last[j] != key:
                self.hits[j] = weight_delta(mem, first, stop, s.layer_num, outputs, action)
                self.last[j] = key
            hits, counts = self.hits[j]
            mem.weights.access.update(counts)
            mem.stats["weight_hits"] += hits

            t.fence = tl.fence
            t.total[0] = t.total[1] = 0.
            for i, dev in enumerate(self.devices):
                t.comp[i], t.tx[i], t.rx[i] = tl.compute[dev], tl.tx.get(dev, 0.), tl.rx.get(dev, 0.)
            residual = self.stage(ct.byref(t), bits, times, attention, first, stop, s.layer_num,
                                  len(rows), n, outputs, s.dim, width, s.ffn_dim, kb, vb, residual)
            for i, dev in enumerate(self.devices):
                tl.compute[dev] = t.comp[i]
                if t.tx[i]:
                    tl.tx[dev] = t.tx[i]
                if t.rx[i]:
                    tl.rx[dev] = t.rx[i]
            tl.compute_us[j][:] = t.total
            if j+1 < hw.stages:
                residual = tl.handoff(2*n*s.dim, residual)
        for i, dev in enumerate(self.devices):
            if t.busy[i]:
                tl.busy[dev] = t.busy[i]
        for tag, size in zip(("activation", "kv_K", "kv_V", "attention_scores", "all_reduce"), t.bytes):
            if size:
                tl.bytes[tag] += size
        for i, interval in enumerate(tl.intervals):
            interval.n = t.count[i]
