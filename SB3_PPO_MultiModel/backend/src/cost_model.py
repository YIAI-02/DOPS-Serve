"""Fast operator timing for PPO, fixed placement and Bifocal."""
from __future__ import annotations

import config as _config
from config import DEVICE_PREFERRED_FORMAT, FORMAT_SIZE_MULTIPLIER, HOST_NAME
from costmodel_impl.compute_mixin import CostModelComputeMixin
from costmodel_impl.estimate_mixin import CostModelEstimateMixin
from costmodel_impl.shared import _normalize_npu_weight_op_name, _normalize_weight_format_token
from dtype_utils import normalize_dtype_token
from hardware import DeviceSpec
from stats_recorder import get_simulation_logger
from task_graph import TaskNode


class CostModel(CostModelComputeMixin, CostModelEstimateMixin):
    npu_backend = "fast"
    pim_fast_mode = True

    def __init__(self, cluster, cfg):
        if cfg["npu_backend"] != "fast" or not cfg["pim_fast_mode"]:
            raise ValueError("This environment supports Fast timing only")
        self.cluster = cluster
        self.dtype = normalize_dtype_token(cfg["dtype"])
        self.logger = get_simulation_logger("/dev/null")
        self.fast_model = cfg["fast_model"]
        self.uniform_qwen3 = cfg["model_variant"].startswith("qwen3-")
        self.pim_weight_load_overlap_ratio = cfg["pim_weight_load_overlap_ratio"]
        self.weight_load_compute_overlap_ratio = cfg["weight_load_compute_overlap_ratio"]
        if not (0 <= self.pim_weight_load_overlap_ratio <= 1 and 0 <= self.weight_load_compute_overlap_ratio <= 1):
            raise ValueError("Weight overlap ratios must be in [0, 1]")
        if not 0 < self.fast_model["utilization"] <= 1:
            raise ValueError("Fast utilization must be in (0, 1]")
        self.matmul_utilization = self.fast_model.get("matmul_utilization", {})
        for device in ("npu", "pim"):
            if self.matmul_utilization:
                rates = self.matmul_utilization[device]
                if not (0 < rates["compute"] <= 1 and 0 < rates["bandwidth"] <= 1
                        and 0 < rates.get("decode_projection_bandwidth", rates["bandwidth"]) <= 1):
                    raise ValueError(f"Fast {device} matmul utilization must be in (0, 1]")
            if self.fast_model["launch_us"][device] < 0:
                raise ValueError(f"Negative {device} kernel launch cost")

    def get_host_device(self) -> DeviceSpec:
        if HOST_NAME in self.cluster.devices:
            return self.cluster.devices[HOST_NAME]
        cpus = self.cluster.devices_by_type('cpu')
        return cpus[0] if cpus else next(iter(self.cluster.devices.values()))

    def device_preferred_fmt(self, dev: DeviceSpec) -> str:
        return DEVICE_PREFERRED_FORMAT.get(dev.type, 'ND')

    def format_size(self, size_bytes: int, fmt: str) -> int:
        m = float(FORMAT_SIZE_MULTIPLIER.get(fmt, 1.0))
        return int(size_bytes * m)

    def weight_storage_format(self, fmt: str) -> str:
        return _normalize_weight_format_token(fmt, allow_compute=False)

    def weight_storage_bytes(self, size_nd_bytes: int, fmt: str) -> int:
        return int(self.format_size(int(size_nd_bytes), self.weight_storage_format(fmt)))

    def weight_host_source_format(self, fmt: str, dev_or_type: DeviceSpec | str) -> str:
        src = self.weight_storage_format(str(fmt))
        dev_type = str(getattr(dev_or_type, 'type', dev_or_type) or '').strip().lower()
        if src != 'DUAL':
            return str(src)
        if dev_type == 'pim':
            return 'PIM-OPT'
        if dev_type == 'npu':
            return 'NZ'
        return 'NZ'

    def weight_resident_format(self, host_src_fmt: str, dev: DeviceSpec) -> str:
        dev_type = str(getattr(dev, 'type', '') or '').lower()
        src = _normalize_weight_format_token(str(host_src_fmt), allow_compute=False)
        if dev_type == 'pim':
            return 'PIM-OPT'
        if src == 'DUAL':
            return self.weight_host_source_format(src, dev)
        return str(src)

    def npu_weight_compute_format(self, node: TaskNode) -> str:
        attrs = getattr(node, 'attrs', {}) or {}
        for key in ('npu_weight_target_format', 'npu_cube_weight_format', 'weight_compute_format', 'cube_weight_format'):
            val = attrs.get(key)
            if val not in (None, ''):
                return _normalize_weight_format_token(str(val), allow_compute=True)
        op = _normalize_npu_weight_op_name(node)
        mapping = getattr(_config, 'NPU_WEIGHT_TARGET_FORMAT_BY_OP', {}) or {}
        if op not in mapping:
            raise ValueError(
                f"Missing explicit NPU cube target format for weight op='{op}'. "
                'Please set config.NPU_WEIGHT_TARGET_FORMAT_BY_OP or annotate node.attrs.'
            )
        return _normalize_weight_format_token(str(mapping[op]), allow_compute=True)

    def pim_local_weight_load_time(self, size_nd_bytes, src_storage_fmt, *, dev):
        return self.pim_write_time(self.weight_storage_bytes(size_nd_bytes, src_storage_fmt), dev)

    def pim_local_weight_write_only_time(self, size_nd_bytes, *, dev):
        return self.pim_write_time(size_nd_bytes, dev)

    def pim_local_weight_pack_only_est_time(self, size_nd_bytes, src_storage_fmt, *, dev):
        return 0.0

    def weight_transfer_comm_bytes(self, size_nd_bytes: int, src_storage_fmt: str, *, dev_or_type: DeviceSpec | str | None = None) -> int:
        fmt = str(src_storage_fmt)
        if dev_or_type is not None:
            fmt = self.weight_host_source_format(fmt, dev_or_type)
        else:
            fmt_norm = self.weight_storage_format(fmt)
            if fmt_norm == 'DUAL':
                raise ValueError('weight_transfer_comm_bytes requires dev_or_type when src_storage_fmt is DUAL')
            fmt = fmt_norm
        return int(self.weight_storage_bytes(int(size_nd_bytes), str(fmt)))
