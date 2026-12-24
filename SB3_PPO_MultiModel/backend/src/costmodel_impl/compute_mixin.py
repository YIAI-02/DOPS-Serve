"""Fast Roofline timing. Device bandwidth is stored in GiB/s internally."""
from __future__ import annotations

import math
from typing import Optional

from hardware import DeviceSpec
from .shared import WeightComputeStageBreakdown


class CostModelComputeMixin:
    def _compute_utilization(self, flops, dev):
        if dev.type == "cpu":
            return 1.0
        p = self.fast_model[dev.type]
        if flops <= p["flops_low"]:
            return p["min_util"]
        if flops >= p["flops_high"]:
            return p["max_util"]
        x = p["slope"] * math.log10(flops / p["knee_flops"])
        return p["min_util"] + (p["max_util"] - p["min_util"]) / (1 + math.exp(-x))

    def effective_tflops(self, flops, dev):
        return dev.tflops * self._compute_utilization(flops, dev)

    def flop_time(self, flops, dev):
        return flops / (self.effective_tflops(flops, dev) * 1e12)

    def mem_time(self, bytes_amount, dev):
        utilization = self.fast_model.get(dev.type, {}).get("bw_util", 1)
        return bytes_amount / (dev.mem_bw_GBs * 2**30 * utilization)

    def kernel_launch_overhead_s(self, op_key, dev, *, phase="prefill"):
        if dev.type == "cpu":
            return 0.0
        p = self.fast_model[dev.type]
        us = p.get("by_op_us", {}).get(op_key, p["launch_us"])
        return us * (p["prefill_scale"] if phase == "prefill" else 1) * 1e-6

    def _fast_stage(self, node, dev, batch, seq_len, phase, weight_bytes):
        rd, wr = self.estimate_activation_bytes(node, batch, seq_len, phase)
        rd += weight_bytes
        memory = self.pim_mem_time(rd, wr, dev) if dev.type == "pim" else self.mem_time(rd + wr, dev)
        compute = self.flop_time(self.estimate_flops(node, batch, seq_len, phase), dev)
        scale = self._time_scale_hint(node, dev.type)
        launch = self.kernel_launch_overhead_s(node.name, dev, phase=phase)
        return memory * scale, compute * scale, launch

    def weighted_compute_stage(self, node, dev, label, batch, seq_len, phase, *, resident_weight_fmt):
        # 缓存命中只免去外部加载，权重仍须从设备本地内存读取。
        size = self.weight_storage_bytes(node.weight_size, resident_weight_fmt)
        memory, compute, launch = self._fast_stage(node, dev, batch, seq_len, phase, size)
        return WeightComputeStageBreakdown(
            total_s=max(memory, compute) + launch, b1_s=memory, b2_s=compute,
            compute_fmt=self.npu_weight_compute_format(node) if dev.type == "npu" else "PIM-OPT",
            backend=f"{dev.type}_fast", combine_rule="max", launch_overhead_s=launch,
        )

    def node_device_cost(self, node, dev, label, batch, seq_len, phase):
        memory, compute, launch = self._fast_stage(node, dev, batch, seq_len, phase, node.weight_size or 0)
        return max(memory, compute) + launch

    def _pim_parallel_access_bytes(self, dev: Optional[DeviceSpec] = None) -> int:
        cfg = {}
        try:
            if dev is not None:
                cfg = getattr(dev, 'pim_memory', None) or {}
        except Exception:
            cfg = {}
        if not cfg:
            cfg = getattr(self.cluster, 'pim_memory', None) or {}
        if not isinstance(cfg, dict):
            return 0
        addr = cfg.get('addr_map') or cfg.get('address_map') or cfg.get('addrmap') or {}
        if not isinstance(addr, dict):
            addr = {}

        unit = str(cfg.get('addr_map_unit', cfg.get('addr_map_units', 'bits')) or 'bits').strip().lower()

        # Line bytes (L_B)
        line_bytes = cfg.get('line_bytes') or cfg.get('line_bytes_B') or cfg.get('line_size_B')
        if line_bytes is None:
            off = addr.get('offset', 6)
            try:
                if unit in ('bits', 'bit'):
                    line_bytes = 1 << int(off)
                else:
                    # Treat offset as bytes when unit != bits
                    line_bytes = int(off)
            except Exception:
                line_bytes = 64
        try:
            line_bytes = int(line_bytes)
        except Exception:
            line_bytes = 64
        line_bytes = max(1, int(line_bytes))

        # Channel/bank parallelism
        ch = addr.get('channel', addr.get('channels', 0))
        bk = addr.get('bank', addr.get('banks', 0))
        try:
            if unit in ('bits', 'bit'):
                num_ch = 1 << int(ch) if ch is not None else 1
                num_bk = 1 << int(bk) if bk is not None else 1
            else:
                num_ch = int(ch) if ch is not None else 1
                num_bk = int(bk) if bk is not None else 1
        except Exception:
            num_ch, num_bk = 1, 1

        num_ch = max(1, int(num_ch))
        num_bk = max(1, int(num_bk))
        return int(line_bytes) * int(num_ch) * int(num_bk)

    def pim_read_time(self, bytes_amount: int, dev: DeviceSpec) -> float:
        """PIM read latency (seconds) using line-latency model when available."""
        return float(self.pim_mem_time(int(bytes_amount or 0), 0, dev))

    def pim_write_time(self, bytes_amount: int, dev: DeviceSpec) -> float:
        """PIM write latency (seconds) using line-latency model when available."""
        return float(self.pim_mem_time(0, int(bytes_amount or 0), dev))

    def pim_mem_time(self, read_bytes: int, write_bytes: int, dev: DeviceSpec) -> float:
        """
        PIM memory time estimation.
            n_rd = ceil(read_bytes  / bytes_per_access)
            n_wr = ceil(write_bytes / bytes_per_access)
         """
        read_bytes = int(read_bytes or 0)
        write_bytes = int(write_bytes or 0)
        if read_bytes <= 0 and write_bytes <= 0:
            return 0.0

        # Only meaningful for PIM; other devices use bandwidth-only model.
        if str(getattr(dev, 'type', '')).lower() != 'pim':
            return float(self.mem_time(int(read_bytes + write_bytes), dev))

        if not dev.pim_read_latency_ns and not dev.pim_write_latency_ns:
            return self.mem_time(read_bytes + write_bytes, dev)
        bytes_per_access = int(self._pim_parallel_access_bytes(dev) or 0)
        rd_lat_ns = float(getattr(dev, 'pim_read_latency_ns', getattr(dev, 'read_latency_ns', 0.0)) or 0.0)
        wr_lat_ns = float(getattr(dev, 'pim_write_latency_ns', getattr(dev, 'write_latency_ns', 0.0)) or 0.0)

        if bytes_per_access > 0 and (rd_lat_ns > 0.0 or wr_lat_ns > 0.0):
            import math
            n_rd = int(math.ceil(float(read_bytes) / float(bytes_per_access))) if read_bytes > 0 else 0
            n_wr = int(math.ceil(float(write_bytes) / float(bytes_per_access))) if write_bytes > 0 else 0
            return float(n_rd) * float(rd_lat_ns) * 1e-9 + float(n_wr) * float(wr_lat_ns) * 1e-9

        # Fallback: bandwidth model (kept for backward compatibility).
        bw = float(getattr(dev, 'mem_bw_GBs', 0.0) or 0.0) * (1024**3)
        if bw <= 0.0:
            return float('inf')
        t_rd = float(read_bytes) / bw if read_bytes > 0 else 0.0
        t_wr = float(write_bytes) / bw if write_bytes > 0 else 0.0
        return float(t_rd + t_wr)

    def comm_cost(self, src: DeviceSpec, dst: DeviceSpec, bytes_amount: int) -> float:
        """
            T = L + O + n_hat / B
            n_hat = n + ceil(n / MaxPayload) * FlitSize
        """
        if src.name == dst.name:
            return 0.0
        bytes_amount = int(bytes_amount or 0)
        if bytes_amount <= 0 or src.name == dst.name:
            return 0.0

        spec = self.cluster.get_link_spec(src.name, dst.name)
        bw_Bps = float(getattr(spec, "bw_GBs", 0.0) or 0.0) * (1024**3)
        if bw_Bps <= 0.0:
            return float("inf")

        flit = int(getattr(spec, "flit_size_B", 0) or 0)
        maxp = int(getattr(spec, "max_payload_B", 0) or 0)

        n_hat = int(bytes_amount)
        if flit > 0 and maxp > 0:
            packets = (int(bytes_amount) + int(maxp) - 1) // int(maxp)
            n_hat = int(bytes_amount) + int(packets) * int(flit)

        L = float(getattr(spec, "latency_s", 0.0) or 0.0)
        O = float(getattr(spec, "overhead_s", 0.0) or 0.0)
        return float(L + O + float(n_hat) / bw_Bps)

    def format_conversion_time(self, size_src_bytes, src_fmt, dst_fmt, dev):
        return 0.0

    def combine_transfer_and_convert(self, src, dst, bytes_amount, src_fmt, dst_fmt, *, nonoverlap=None):
        return self.comm_cost(src, dst, bytes_amount)
