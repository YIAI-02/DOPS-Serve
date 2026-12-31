"""Optional native KV storage for the 1N4P serving environment."""
import ctypes as ct
from functools import lru_cache
from weakref import ref

import numpy as np

from .kv_cache import BLOCK, ROW_BYTES
from .memory_manager import MemoryManager


class NeedsMigration(Exception):
    """Retry this forward from committed memory with the Python migration path."""


Int, Wide, Ptr = ct.c_int, ct.c_int64, ct.c_void_p
Drop = ct.CFUNCTYPE(Wide, ct.py_object, Int)


@Drop
def evict_weight(memory, side):
    if not memory.weights.entries[side]:
        return 0
    memory.stats["weights_evicted"] += len(memory.hw.devices(side))
    return memory.weights.evict(side)


@lru_cache
def library(path):
    lib = ct.CDLL(path)
    lib.kv_layout.argtypes = [Ptr, Int, Int]
    lib.kv_layout.restype = ct.c_size_t
    lib.kv_access.argtypes = [Ptr, Int, Int, Int, Ptr, Int, Ptr, Wide, Drop, ct.py_object]
    lib.kv_access.restype = Wide
    lib.kv_unpin.argtypes = [Ptr]
    lib.kv_unpin.restype = None
    lib.kv_release.argtypes = [Ptr, Int, Int, Int]
    lib.kv_dump.argtypes = [Ptr, Int, Ptr, Ptr]
    return lib


class NativeKV:
    def __init__(self, owner, lib, requests, groups, slots, block_size, previous=None):
        self.owner = ref(owner)
        self.lib, self.requests = lib, requests
        self.batch, self.groups, self.slots = len(requests), groups, slots
        self.block_size = block_size
        self.last_rows = self.rows = None
        self.charge = (Wide * 6)()
        if previous is None:
            self.buffer = np.zeros(lib.kv_layout(None, groups, slots), dtype=np.uint8)
        else:
            self.buffer = previous.copy()
        self.address = self.buffer.ctypes.data
        lib.kv_layout(self.address, groups, slots)

    def fork(self, owner):
        return NativeKV(owner, self.lib, self.requests, self.groups, self.slots,
                        self.block_size, self.buffer)

    def _access(self, op, side, tl, layer=0, kind="K", rows=None, size=0):
        if rows is not None and rows is not self.last_rows:
            self.rows = (Int * (3*len(rows)))(
                *(i for r in rows for i in (self.requests[r.request_id], r.history, r.tokens)))
            self.last_rows = rows
        m, q = self.owner(), self.charge
        q[0], q[1], q[2], q[3] = m.used[side], m.peak[side], m.capacity[side], self.block_size[side]
        q[4] = q[5] = 0
        base = (2*layer + (kind == "V")) * self.batch
        n = self.lib.kv_access(self.address, op, side, base, self.rows, len(rows) if rows else 0,
                               q, size, evict_weight, m)
        if n == -1:
            raise NeedsMigration
        if n == -2:
            raise RuntimeError(f"Missing live KV rows at layer {layer} {kind} for {rows}")
        if n < 0:
            raise IndexError(f"KV access outside trace at layer {layer} {kind} for {rows}")
        m.used[side], m.peak[side] = q[0], q[1]
        if q[4]:
            m.stats["redundant_blocks_evicted"] += q[4]
        if q[5]:
            tl.fence = tl.end
        return n

    def reserve(self, side, size, tl):
        self._access(2, side, tl, size=size)

    def append(self, side, layer, kind, rows, tl):
        self._access(0, side, tl, layer, kind, rows)

    def ensure(self, side, layer, kind, rows, ready, tl):
        missing = self._access(1, side, tl, layer, kind, rows)
        return tl.move(1-side, side, missing*ROW_BYTES, ready, "kv_" + kind)

    def unpin(self):
        self.lib.kv_unpin(self.address)

    def release(self, side, request_id):
        n = self.lib.kv_release(self.address, side, self.requests[request_id], self.batch)
        return n*self.block_size[side]

    def dump(self):
        def group(g):
            index, rid = divmod(g, self.batch)
            return names[rid], index//2, ("K", "V")[index % 2]

        names = list(self.requests)
        pairs = np.empty((self.groups*self.slots, 2), dtype=np.int32)
        prefix = np.empty(self.groups, dtype=np.int32)
        blocks, full = [{}, {}], [{}, {}]
        for side in (0, 1):
            n = self.lib.kv_dump(self.address, side, pairs.ctypes.data, prefix.ctypes.data)
            for page, mask in pairs[:n]:
                g, b = divmod(int(page), self.slots)
                blocks[side][(*group(g), b)] = int(mask)
            full[side] = {group(g):int(p) for g,p in enumerate(prefix) if p}
        return blocks, full

    @property
    def blocks(self):
        return self.dump()[0]


class NativeMemoryManager(MemoryManager):
    @classmethod
    def start(cls, template, trace, layers, path):
        # 热启动模板的请求已完成，只有权重驻留。页表按实际请求长度分配。
        m = cls(template.hw)
        m.used = template.used.copy()
        m.peak = m.used.copy()
        m.weights.entries = [w.copy() for w in template.weights.entries]
        requests = {r.request_id:i for i,r in enumerate(trace)}
        slots = max((r.input_length + r.output_length - 2)//BLOCK + 1 for r in trace)
        groups = len(trace)*layers*2
        if 2*groups*slots + 64 > 64**5:
            raise ValueError("KV page order exceeds five bitmap levels")
        m.kv = NativeKV(m, library(path), requests, groups, slots, template.kv.block_size)
        return m

    def _copy(self, other):
        other.weights.entries = [w.copy() for w in self.weights.entries]
        other.used, other.peak, other.capacity = self.used.copy(), self.peak.copy(), self.capacity.copy()
        return other

    def fork(self):
        other = self._copy(NativeMemoryManager(self.hw))
        other.kv = self.kv.fork(other)
        return other

    def as_python(self):
        other = self._copy(MemoryManager(self.hw))
        other.kv.blocks, other.kv.full_prefix = self.kv.dump()
        return other

    def _reserve(self, side, size, tl):
        if self.used[side] + size > self.capacity[side]:
            self.kv.reserve(side, size, tl)
        else:
            self.used[side] += size
            self.peak[side] = max(self.peak[side], self.used[side])

    def finish(self, finished):
        self.kv.unpin()
        for side in (0, 1):
            self.used[side] -= self.workspace[side]
            self.workspace[side] = 0
            for rid in finished:
                self.used[side] -= self.kv.release(side, rid)
