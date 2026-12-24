from __future__ import annotations
from .scheduler_common import *

class CommManager:

    def __init__(self, cluster: Cluster, cost: CostModel, stats: StatsRecorder | None = None):
        self.cluster = cluster
        self.cost = cost
        self.timeline_end: Dict[Tuple[str, str], float] = {}
        self.stats = stats
        self.preview_ports = None

    def reserve(
        self,
        src: str,
        dst: str,
        bytes_amount: int,
        earliest: float,
        commit: bool = True,
        tag: str | None = None,
        extra: dict | None = None,
        local_tl: dict | None = None,
    ):
        """Reserve a single directed transfer (src->dst) on the comm timeline."""
        bytes_amount = int(bytes_amount or 0)
        earliest = float(earliest or 0.0)
        if src == dst or bytes_amount <= 0:
            if self.cluster.topology != "switch":
                key = (src, dst)
                earliest = max(earliest, self.timeline_end.get(key, 0.0))
                if commit:
                    self.timeline_end[key] = earliest
            return earliest, earliest

        if self.cluster.topology == "switch":
            tx, rx = src, dst
            if self.cluster.shared_pim_port:
                # 同一张 MPW 卡对外共享 PCIe，卡内传输仍走各 rank 的时钟。
                src_pim = self.cluster.devices[src].type == "pim"
                dst_pim = self.cluster.devices[dst].type == "pim"
                if src_pim != dst_pim:
                    if src_pim:
                        tx = "PIM-card"
                    else:
                        rx = "PIM-card"
            keys = (("tx", tx), ("rx", rx))
        else:
            keys = ((src, dst),)
        trial = local_tl if local_tl is not None else self.preview_ports
        start = max(earliest, max(self.timeline_end.get(key, 0.0) for key in keys))
        if not commit and trial is not None:
            start = max(start, max(trial.get(key, 0.0) for key in keys))

        src_dev = self.cluster.devices.get(str(src))
        dst_dev = self.cluster.devices.get(str(dst))
        if src_dev is None or dst_dev is None:
            dt = float("inf")
        else:
            dt = float(self.cost.comm_cost(src_dev, dst_dev, int(bytes_amount)))

        end = float(start + dt)

        timeline = self.timeline_end if commit else trial
        if timeline is not None:
            for key in keys:
                timeline[key] = end
        if commit:
            if self.stats is not None:
                try:
                    self.stats.log_comm(
                        src=str(src),
                        dst=str(dst),
                        bytes=int(bytes_amount),
                        start=float(start),
                        end=float(end),
                        tag=tag or "comm",
                        extra=extra,
                    )
                except AttributeError:
                    pass

        return (float(start), float(end))


