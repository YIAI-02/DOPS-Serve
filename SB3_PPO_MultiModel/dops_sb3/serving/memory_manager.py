"""Shared admission and eviction for weights, KV and activation workspaces."""
from collections import Counter

from .kv_cache import KVCache
from .weight_cache import WeightCache


class CapacityError(RuntimeError):
    pass


class MemoryManager:
    """Track per-rank usage on each side. TP shards within a group have equal size."""
    kv_layers = 1

    def __init__(self, hw):
        self.hw = hw
        self.weights = WeightCache()
        self.kv = KVCache(hw.npu_tp, hw.tp, self._reserve)
        self.workspace = [0, 0]
        self.used = [hw.embedding_bytes // ranks for ranks in (hw.npu_tp, hw.tp)]
        self.peak = self.used.copy()
        self.capacity = [hw.npu_bytes * hw.stages, hw.pim_bytes * hw.stages]
        self.stats = Counter()

    def fork(self):
        """Start a forward with fresh counters. A rejected admission changes no live data."""
        other = MemoryManager(self.hw)
        other.weights.entries = [w.copy() for w in self.weights.entries]
        other.kv.blocks = [b.copy() for b in self.kv.blocks]
        other.kv.full_prefix = [p.copy() for p in self.kv.full_prefix]
        other.used = self.used.copy()
        other.peak = self.peak.copy()
        return other

    def snapshot(self):
        result = {}
        for side in (0, 1):
            blocks = self.kv.blocks[side]
            usage = dict(used=self.used[side], peak=self.peak[side], capacity=self.capacity[side],
                         weight=sum(self.weights.entries[side].values()), activation=self.workspace[side],
                         kv=len(blocks)*self.kv.block_size[side],
                         kv_rows=self.kv_layers*sum(mask.bit_count() for mask in blocks.values()))
            for d in self.hw.devices(side):
                result[d] = usage.copy()
        return result

    def _discard(self, side, key):
        self.kv.discard(side, key)
        self.used[side] -= self.kv.block_size[side]

    def _reserve(self, side, size, tl, migrate=True, *, count=1):
        limit = self.capacity[side] - size * count
        if self.used[side] > limit:
            # Wait for in-flight consumers and DMA before reusing victim memory.
            tl.fence = tl.end
            for key in self.kv.keys(side, redundant=True):
                self._discard(side, key)
                self.stats["redundant_blocks_evicted"] += 1
                if self.used[side] <= limit:
                    break
            if count > 1 and self.used[side] > limit:
                # 冗余副本不够时逐块申请，保留权重淘汰、迁移和峰值统计的原顺序。
                for _ in range(count):
                    self._reserve(side, size, tl)
                return
            while self.used[side] > limit and self.weights.entries[side]:
                self.used[side] -= self.weights.evict(side)
                self.stats["weights_evicted"] += len(self.hw.devices(side))
            if migrate and self.used[side] > limit:
                for key in self.kv.keys(side):
                    self.kv.migrate(side, key, tl)
                    self._discard(side, key)
                    self.stats["kv_migrations"] += 1
                    if self.used[side] <= limit:
                        break
            if self.used[side] > limit:
                spare = self.capacity[side] - self.used[side]
                raise CapacityError(f"{self.hw.devices(side)} need {size} bytes each, {spare} available")
        self.used[side] += size * count
        self.peak[side] = max(self.peak[side], self.used[side])

    def activate(self, side, size, tl):
        self._reserve(side, size, tl)
        self.workspace[side] = size

    def weight(self, side, key, size, ready, tl):
        devices = self.hw.devices(side)
        if self.weights.hit(side, key, devices):
            self.stats["weight_hits"] += len(devices)
            return dict.fromkeys(devices, ready)
        self._reserve(side, size, tl)
        self.stats["weight_misses"] += len(devices)
        self.weights.entries[side][key] = size
        return {d: tl.transfer("Host", d, size, ready, "weight") for d in devices}

    def finish(self, finished):
        self.kv.unpin()
        for side in (0, 1):
            self.used[side] -= self.workspace[side]
            self.workspace[side] = 0
            if finished:
                for key in list(self.kv.blocks[side]):
                    if key[0] in finished:
                        self._discard(side, key)
