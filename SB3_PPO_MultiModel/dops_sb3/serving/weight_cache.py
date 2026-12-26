"""Per-side LRU of device-local shards and per-device weight access counts."""
from collections import Counter, OrderedDict

WEIGHTS = ("Q", "K", "V", "O", "W1", "W3", "W2")


class WeightCache:
    def __init__(self):
        self.entries = [OrderedDict(), OrderedDict()]
        self.access = Counter()

    def residency(self, layers):
        return [sum((layer, op) in cache for layer in range(layers))/layers
                for cache in self.entries for op in WEIGHTS]

    def hit(self, side, key, devices):
        cache = self.entries[side]
        present = key in cache
        if present:
            cache.move_to_end(key)
        for d in devices:
            self.access[d, key[1], "hits" if present else "misses"] += 1
        return present

    def evict(self, side):
        _, size = self.entries[side].popitem(last=False)
        return size
