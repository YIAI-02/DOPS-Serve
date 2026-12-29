"""Paged KV copies. Each 16-bit mask tracks valid rows of a single K or V block."""
from heapq import heappop, heappush
from weakref import WeakMethod


BLOCK = 16
ROW_BYTES = 8 * 128 * 2  # Qwen3 三个模型均有 8 个 KV 头，每头 128 个 16 位元素。


class KVCache:
    def __init__(self, npu_tp, pim_tp, reserve):
        # 避免已提交的旧快照和绑定方法互相持有数十万条 KV 记录。
        self._reserve = WeakMethod(reserve)
        self.blocks = [{}, {}]
        self.block_size = [BLOCK*ROW_BYTES//parts for parts in (npu_tp, pim_tp)]
        # 每个 (请求, 层, K/V) 从块 0 开始连续齐全的整块数。尾块仍逐行校验。
        self.full_prefix = [{}, {}]
        self._pinned_prefix = {}
        self.pinned = set()
        self._order = [None, None]
        self._victims = [[], []]
        self._changed = set()
        self._serial = 0

    def discard(self, side, key):
        del self.blocks[side][key]
        group, b = key[:3], key[3]
        prefix = self.full_prefix[side]
        if b < prefix.get(group, 0):
            if b:
                prefix[group] = b
            else:
                del prefix[group]

    def _pinned(self, key):
        return key in self.pinned or key[3] < self._pinned_prefix.get(key[:3], 0)

    def unpin(self):
        self._pinned_prefix.clear()
        self.pinned.clear()
        for side, order in enumerate(self._order):
            if order is not None:
                for key in self._changed:
                    if self._redundant(side, key):
                        heappush(self._victims[side], (order[key], key))
        self._changed.clear()

    def _redundant(self, side, key):
        mask = self.blocks[side].get(key, 0)
        return mask and not (mask & ~self.blocks[1-side].get(key, 0))

    def keys(self, side, *, redundant=False):
        if not redundant:
            yield from (k for k in list(self.blocks[side]) if not self._pinned(k))
            return
        if not self.blocks[1-side]:
            return
        # 只在首次需要腾空间时建立副本索引。用原字典插入顺序挑选，锁定块等解锁后再参与。
        heap = self._victims[side]
        if self._order[side] is None:
            order = self._order[side] = {k:i for i,k in enumerate(self.blocks[side])}
            self._serial = max(self._serial, len(order))
            heap.extend((i,k) for k,i in order.items() if self._redundant(side, k))
        # 读者可能只查看候选，也可能在回收一个块后提前停止。保留未被移除的项。
        kept = {}
        try:
            while heap:
                i, key = heappop(heap)
                if self._order[side][key] != i or not self._redundant(side, key):
                    continue
                if self._pinned(key):
                    self._changed.add(key)
                elif key not in kept:
                    kept[key] = i
                    yield key
                    if key not in self.blocks[side]:
                        del kept[key]
        finally:
            for key, i in kept.items():
                if key in self.blocks[side]:
                    heappush(heap, (i, key))

    def migrate(self, side, key, tl):
        other = 1-side
        if key not in self.blocks[other]:
            self._allocate(other, key, tl, migrate=False)
        mask = self.blocks[side][key]
        present = self.blocks[other].get(key, 0)
        size = (mask & ~present).bit_count() * ROW_BYTES
        tl.fence = tl.move(side, other, size, tl.end, "kv_migrate")
        self.blocks[other][key] = present | mask

    def _allocate(self, side, key, tl, *, migrate=True):
        self._reserve()(side, self.block_size[side], tl, migrate=migrate)
        self.blocks[side][key] = 0
        if self._order[side] is not None:
            self._order[side][key] = self._serial
            self._serial += 1

    def _block(self, side, key, tl):
        self.pinned.add(key)
        if key not in self.blocks[side]:
            self._allocate(side, key, tl)

    def append(self, side, layer, kind, rows, tl):
        for row in rows:
            end = row.history + row.tokens
            for b in range(row.history//BLOCK, (end-1)//BLOCK + 1):
                key = row.request_id, layer, kind, b
                self._block(side, key, tl)
                lo, hi = max(0, row.history-b*BLOCK), min(BLOCK, end-b*BLOCK)
                self.blocks[side][key] |= (1 << hi) - (1 << lo)
                self._changed.add(key)

    def _fill_missing(self, side, group, start, stop, tl):
        # 只合并目标侧连续缺失的整块。遇到已驻留块即停止，避免提前锁定后续淘汰候选。
        local, remote = self.blocks[side], self.blocks[1-side]
        full = (1 << BLOCK) - 1
        keys = []
        for b in range(start, stop):
            key = (*group, b)
            if key in local:
                break
            if remote.get(key) != full:
                raise RuntimeError(f"Missing live KV rows for {key}")
            keys.append(key)
        count = len(keys)
        self._pinned_prefix[group] = max(self._pinned_prefix.get(group, 0), start + count)
        self._reserve()(side, self.block_size[side], tl, count=count)
        local.update(dict.fromkeys(keys, full))
        self._changed.update(keys)
        if self._order[side] is not None:
            self._order[side].update(zip(keys, range(self._serial, self._serial + count)))
            self._serial += count
        return count

    def ensure(self, side, layer, kind, rows, ready, tl):
        """Coalesce missing valid rows into one scatter/gather DMA per rank and K/V."""
        missing = 0
        for row in rows:
            length = row.history + row.tokens
            group = row.request_id, layer, kind
            prefix = self.full_prefix[side].get(group, 0)
            start = min(prefix, length//BLOCK)
            if start:
                # 跳过扫描的块也在本层使用，和逐块锁定一样，两侧都不能回收。
                self._pinned_prefix[group] = max(start, self._pinned_prefix.get(group, 0))
            b = start
            while b * BLOCK < length:
                key = row.request_id, layer, kind, b
                if b < length//BLOCK and key not in self.blocks[side]:
                    count = self._fill_missing(side, group, b, length//BLOCK, tl)
                    missing += count * BLOCK
                    b += count
                    continue
                self._block(side, key, tl)
                want = (1 << min(BLOCK, length-b*BLOCK)) - 1
                need = want & ~self.blocks[side][key]
                if need & ~self.blocks[1-side].get(key, 0):
                    raise RuntimeError(f"Missing live KV rows for {key}")
                if need:
                    missing += need.bit_count()
                    self.blocks[side][key] |= need
                    self._changed.add(key)
                b += 1
            if length//BLOCK > prefix:
                self.full_prefix[side][group] = length//BLOCK
        return tl.move(1-side, side, missing*ROW_BYTES, ready, "kv_" + kind)
