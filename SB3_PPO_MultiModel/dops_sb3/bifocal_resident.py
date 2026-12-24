"""容量约束的 Bifocal 热启动规划。只用于生成候选，计时另起原版空缓存快照。"""
from collections import Counter

from .bifocal_search import ContinuousBifocal, bifocal_batch, bifocal_evaluator
from .bifocal_warm import ENV
from .execution import cold_snapshot


class ResidentBifocal(ContinuousBifocal):
    """同一权重在每台设备各有一次驻留机会。逐出后再访问仍走原版加载。"""

    def reset_state(self, *, clear_caches=True):
        super().reset_state(clear_caches=clear_caches)
        if clear_caches:
            self.placed = set()
            self.admitted_bytes = Counter()

    def _space(self, name):
        cache = self.buffer.device_cache[name]
        state = self.buffer.pim_state[name]
        used = self.buffer.pim_used_bytes(name)[-1]
        return min(cache.capacity - cache.used, state.limit_bytes - used)

    def _can_admit(self, node, dev):
        wid = self._node_weight_id(node)
        return (wid and (dev.name, wid) not in self.placed
                and not self.buffer.is_cached(dev.name, wid)
                and 0 < self._node_weight_size(node) <= self._space(dev.name))

    def _rank_weight_cached(self, node, dev):
        return self.buffer.is_cached(dev.name, self._node_weight_id(node)) or self._can_admit(node, dev)

    def _weight_load_time(self, node, dev, earliest, commit, **context):
        wid = self._node_weight_id(node)
        if self._can_admit(node, dev):
            fmt = self._weight_storage_format_for_wid(wid)
            resident = self._weight_resident_format(dev, fmt)
            profile = self._weight_service_profile_no_contention(
                node, dev, src_storage_fmt=fmt, cached=True, cached_fmt=resident, **context)
            if commit:
                size = self._node_weight_size(node)
                if not self.buffer.mark_cached(dev.name, wid, size, fmt=resident):
                    raise RuntimeError(f"权重驻留失败 {dev.name} {wid}")
                self.admitted_bytes[dev.name] += size
            result = 0.0, 0.0, profile
        else:
            result = super()._weight_load_time(node, dev, earliest, commit, **context)
        if commit:
            self.placed.add((dev.name, wid))
        return result

    def _estimate_weight_reload_time(self, node, dev, **context):
        if self._can_admit(node, dev):
            return 0.0
        return super()._estimate_weight_reload_time(node, dev, **context)

    def _decode_phase_amortization_bias(self, g, nid, dev, phase):
        if self._can_admit(g.nodes[nid], dev):
            return 0.0
        return super()._decode_phase_amortization_bias(g, nid, dev, phase)

    def _chain_cached_weights(self, g, chain, devs):
        # 只查询链内权重。首算子也占预算，前瞻中的不同副本不能重复花同一块空间。
        free = {d.name: self._space(d.name) for d in devs}
        cached = {name: set() for name in free}
        for nid, dev in zip(chain, devs):
            node = g.nodes[nid]
            wid = self._node_weight_id(node)
            name = dev.name
            if not wid or wid in cached[name]:
                continue
            if self.buffer.is_cached(name, wid):
                cached[name].add(wid)
            else:
                size = self._node_weight_size(node)
                if (name, wid) not in self.placed and 0 < size <= free[name]:
                    cached[name].add(wid)
                free[name] -= size
        return cached


def propose(case, params, environment=ENV):
    b, p, d = case
    evaluator = bifocal_evaluator(params, 0, b, p, d, environment, scheduler_class=ResidentBifocal)
    snapshot = cold_snapshot(evaluator, p, b, d)
    _, plans, stats = bifocal_batch(evaluator, snapshot, params, p, d, d, 4,
                                    save_plans=True, record_traffic=True)
    scheduler = snapshot.scheduler
    info = dict(admitted_B=dict(scheduler.admitted_bytes), score_calls=dict(scheduler.score_calls),
                charged_B=sum(s["bytes_by_transfer"].get("weight_load", 0) for s in stats))
    return {entry["step"]: entry["plan"] for entry in plans}, info
