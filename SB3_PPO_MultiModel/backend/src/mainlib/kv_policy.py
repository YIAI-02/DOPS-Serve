"""Construct the PIM KV layout for a fresh placement graph."""
from dtype_utils import dtype_bytes
from plan_label import PlanLabel


def make_pim_label(cfg, cluster, graph, shape):
    devices = sorted(d.name for d in cluster.devices_by_type("pim"))
    tp = cfg["tp_qkv_effective"]
    per_shard = shape.n_kv_heads // tp
    heads = {}
    offset = 0
    for i, name in enumerate(devices):
        count = per_shard * (tp // len(devices) + int(i < tp % len(devices)))
        heads[name] = list(range(offset, offset + count))
        offset += count

    kv_size = dtype_bytes(cfg["dtype"])
    weights = 0
    for node in graph.nodes.values():
        weights += node.weight_size or 0
        if node.name.upper() in {"K_READ", "V_READ", "KV_READ", "K_WRITE", "V_WRITE", "KV_WRITE"}:
            node.allowed = {"cpu": False, "npu": False, "pim": True}
            kv_size = node.attrs.get("opt", {}).get("kv_dtype_bytes", kv_size)

    per_head = 2 * shape.head_dim * shape.layer_num * kv_size * cfg["batch"] * (cfg["prefill_len"] + cfg["decode_len"])
    capacity = {d: int(cluster.devices[d].mem_capacity_GB * 2**30) for d in devices}
    if any(len(heads[d]) * per_head > capacity[d] for d in devices):
        raise ValueError("Configuration cannot place KV on PIM")
    remaining = sum(capacity.values()) - per_head * shape.n_kv_heads
    label = PlanLabel(kv_in_pim=True, kv_place="pim", pim_mode="kv_pim_by_head",
                      kv_heads_by_pim=heads, kv_bytes_by_pim=dict.fromkeys(devices, 0),
                      kv_head_to_pim={h: d for d in devices for h in heads[d]},
                      pim_weight_capacity_bytes=min(weights, int(remaining)))
    label.kv_dtype_bytes = kv_size
    label.tp_qkv_effective = tp
    label.tp_ffn_effective = cfg["tp_ffn_effective"]
    label.total_weight_bytes = label.fc_total_bytes = weights
    label.weights_preloaded_on_pim = False
    return label
