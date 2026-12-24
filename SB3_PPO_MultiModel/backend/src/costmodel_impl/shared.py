"""Timing records and weight storage formats shared by the scheduler."""
from __future__ import annotations

from dataclasses import dataclass
import config as _config
from task_graph import TaskNode

def clamp_overlap_ratio(value: float | int | None, *, default: float = 0.0) -> float:
    try:
        x = float(default if value is None else value)
    except Exception:
        x = float(default)
    if x != x:
        x = float(default)
    return float(min(1.0, max(0.0, x)))


@dataclass(frozen=True)
class OverlapBreakdown:
    total_s: float
    saved_s: float
    overlap_ratio: float
    first_s: float
    second_s: float



@dataclass(frozen=True)
class WeightComputeStageBreakdown:
    total_s: float
    compute_fmt: str
    backend: str
    combine_rule: str
    b1_s: float = 0.0
    b2_s: float = 0.0
    launch_overhead_s: float = 0.0



def overlap_time(first_s: float, second_s: float, overlap_ratio: float) -> OverlapBreakdown:
    a = max(0.0, float(first_s or 0.0))
    b = max(0.0, float(second_s or 0.0))
    r = clamp_overlap_ratio(overlap_ratio, default=0.0)
    saved = float(r * min(a, b))
    total = float(a + b - saved)
    return OverlapBreakdown(
        total_s=float(total),
        saved_s=float(saved),
        overlap_ratio=float(r),
        first_s=float(a),
        second_s=float(b),
    )



_NPU_WEIGHT_TARGET_FORMATS = frozenset({"ZN", "ZZ"})
_WEIGHT_STORAGE_FORMATS = frozenset(str(x) for x in getattr(_config, 'WEIGHT_STORAGE_FORMATS', ('ND', 'NZ', 'PIM-OPT'))) | frozenset({'DUAL'})


def _normalize_weight_format_token(fmt: str, *, allow_compute: bool = False) -> str:
    raw = str(fmt or '').strip()
    if not raw:
        raise ValueError('Weight format cannot be empty.')
    up = raw.upper().replace('_', '-')
    alias_map = {
        'NPU-OPT': 'NZ',
        'PIM-OPT': 'PIM-OPT',
        'PIMOPT': 'PIM-OPT',
        'NZ': 'NZ',
        'ND': 'ND',
        'ZN': 'ZN',
        'ZZ': 'ZZ',
        'DUAL': 'DUAL',
        'DUAL-COPY': 'DUAL',
        'DUALCOPY': 'DUAL',
        'TWO-COPY': 'DUAL',
        'TWOCOPY': 'DUAL',
        'NZ+PIM-OPT': 'DUAL',
        'NZ+PIMOPT': 'DUAL',
        'PIM-OPT+NZ': 'DUAL',
        'PIMOPT+NZ': 'DUAL',
        'PIM_OPT': 'PIM-OPT',
        'NPU_OPT': 'NZ',
    }
    if up in alias_map:
        up = alias_map[up]
    allowed = set(_WEIGHT_STORAGE_FORMATS)
    if allow_compute:
        allowed |= set(_NPU_WEIGHT_TARGET_FORMATS)
    if up not in allowed:
        raise ValueError(f"Unsupported weight format '{raw}'. Allowed={sorted(allowed)}")
    return up


def _normalize_npu_weight_op_name(node: TaskNode) -> str:
    return str(getattr(node, 'name', '') or '').strip().upper()
