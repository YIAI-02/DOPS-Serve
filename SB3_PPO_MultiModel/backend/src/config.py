# config.py
import logging

RANKU_INCLUDE_AVG_WEIGHT_LOAD: bool = True
HOST_NAME: str = "CPU0"

# Runtime tensor formats (activation / KV / outputs)
DEVICE_PREFERRED_FORMAT = {
    "cpu": "ND",
    "npu": "ND",
    "pim": "ND",
}

# -----------------------------------------------------------------------------
# Weight formats
# -----------------------------------------------------------------------------
WEIGHT_STORAGE_FORMATS = (
    "ND",
    "NZ",
    "PIM-OPT",
    "DUAL",
)

NPU_WEIGHT_TARGET_FORMAT_BY_OP = {
    "Q": "ZN",
    "K": "ZN",
    "V": "ZN",
    "O": "ZZ",
    "FFN_W1": "ZN",
    "FFN_W3": "ZN",
    "FFN_W2": "ZZ",
    "LN": "ND",
    "LM_HEAD": "ZN",
    "MOE_ROUTER": "ZN",
 }
# Format size multipliers (alignment/packing overhead modeling)
FORMAT_SIZE_MULTIPLIER = {
    "ND": 1.0,
    "NZ": 0.9,
    "ZN": 1.0,
    "ZZ": 1.0,
    "PIM-OPT": 1.0,
    "DUAL": 1.0,
}

PIM_RUNTIME_LRU_THRESHOLD: float = 0.95

# =========================
# Operator device constraints
# =========================
OPERATOR_DEVICE_ALLOWED = {
    "Q":       {"cpu": True, "npu": True, "pim": True},
    "K":       {"cpu": True, "npu": True, "pim": True},
    "V":       {"cpu": True, "npu": True, "pim": True},
    "O":       {"cpu": True, "npu": True, "pim": True},
    "FFN_W1":  {"cpu": True, "npu": True, "pim": True},
    "FFN_W2":  {"cpu": True, "npu": True, "pim": True},
    "FFN_W3":  {"cpu": True, "npu": True, "pim": True},

    "QK":      {"cpu": True, "npu": True, "pim": True},
    "SV":      {"cpu": True, "npu": True, "pim": True},
    "SOFTMAX": {"cpu": True, "npu": True, "pim": True},

    "ADD":     {"cpu": True, "npu": True, "pim": True},
    "LN":      {"cpu": True, "npu": True, "pim": True},
    "SWIGLU":  {"cpu": True, "npu": True, "pim": True},
    "GELU":    {"cpu": True, "npu": True, "pim": True},
    "ACT":     {"cpu": True, "npu": True, "pim": True},
    "MOE_ROUTER": {"cpu": True, "npu": True, "pim": False},

    "IDENTITY": {"cpu": True, "npu": True, "pim": True},
    "K_WRITE": {"cpu": True, "npu": True, "pim": True},
    "V_WRITE": {"cpu": True, "npu": True, "pim": True},
    "ALLREDUCE": {"cpu": True, "npu": True, "pim": True},
}

# Global debug switch reflecting the --debug CLI flag
DEBUG_GLOBAL: bool = False

# Logging filter that enforces: only emit DEBUG records when both
# (1) global debug is enabled, and (2) the module's local flag (if provided) is True.
class LocalDebugFilter(logging.Filter):
    def __init__(self, get_local_flag=None):
        super().__init__()
        self.get_local_flag = get_local_flag
    def filter(self, record):
        # Always allow INFO and above
        if record.levelno >= logging.INFO:
            return True
        try:
            from config import DEBUG_GLOBAL
        except Exception:
            DEBUG_GLOBAL = False
        local_ok = True
        if self.get_local_flag is not None:
            try:
                local_ok = bool(self.get_local_flag())
            except Exception:
                local_ok = False
        return bool(DEBUG_GLOBAL) and bool(local_ok)

def attach_local_debug_filter(logger: "logging.Logger", get_local_flag=None):
    """Attach the LocalDebugFilter to a module logger."""
    logger.addFilter(LocalDebugFilter(get_local_flag))

# --- debug logging setup (auto-added) ---
def setup_logging(debug: bool, log_file: str = "./output/debug_log.txt"):
    """
    Configure root logging. When debug is True, logs go to console and a fixed text file.
    Otherwise, silence debug logs by raising level to CRITICAL.
    Also updates config.DEBUG_GLOBAL to reflect CLI flag.
    """
    import logging as _logging
    global DEBUG_GLOBAL
    DEBUG_GLOBAL = bool(debug)

    logger = _logging.getLogger()
    # Remove any pre-existing handlers to avoid duplication
    for h in list(logger.handlers):
        logger.removeHandler(h)
    if debug:
        logger.setLevel(_logging.DEBUG)
        formatter = _logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
        # File handler
        fh = _logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(_logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        # Console handler
        ch = _logging.StreamHandler()
        ch.setLevel(_logging.DEBUG)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        # Silence logs by raising the threshold
        logger.setLevel(_logging.CRITICAL)
# --- end debug logging setup ---

# =========================
# Scheduler algorithm controls
# =========================
SCHED_DEFAULT: str = "HEFT"  

# JointGraphScheduler rolling-window lookahead (receding horizon)
# Used by JointGraphScheduler.schedule_joint() to reduce multi-hop communication thrashing
# in large unrolled decode graphs.
SCHED_JOINT_LK_ENABLE: bool = True
SCHED_JOINT_LK_H: int = 3
SCHED_JOINT_LK_GAMMA: float = 0.0
SCHED_JOINT_LK_CONSIST_LAMBDA: float = 0
SCHED_JOINT_LK_PLAN_HINT_MAX: int =  3
# Weight-reuse bias gain multiplier (eta in bias formula)
SCHED_WEIGHT_BIAS_ETA: float = 0.1
#AMORT
SCHED_DECODE_AMORT_ENABLE = True
SCHED_DECODE_AMORT_ALPHA = 1
SCHED_DECODE_AMORT_RMIN = 1
SCHED_DECODE_AMORT_REUSE_PROB = 1.0
