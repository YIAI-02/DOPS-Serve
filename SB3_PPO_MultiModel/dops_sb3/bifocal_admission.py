"""等长请求的容量准入。PD 与 Bifocal 使用相同的 FIFO 队列、KV 预算和分批边界。"""
from statistics import mean
import time

from .bifocal_pd import pd_batch
from .bifocal_resident import propose
from .bifocal_search import bifocal_batch, bifocal_evaluator
from .execution import RequestShape, make_evaluator


def admission_batches(evaluator, batch, prompt, decode):
    """给每个 PIM 留出一个输出投影分片及其输入输出，避免 KV 占满后 PD 无法执行。"""
    scheduler = evaluator.initial.scheduler
    head = evaluator.compiler.dag.nodes["LM_HEAD_s0"]
    block = evaluator.config["kv_block_tokens"]
    tokens = (prompt + decode + block - 1) // block * block
    scheduler.cost.configure_requests("decode", [RequestShape("row", 1, prompt)])
    rd, wr = scheduler.cost.estimate_activation_bytes(head, 1, prompt + 1, "decode")
    width = min((scheduler.buffer.pim_state[name].limit_bytes - head.weight_size)
                // (tokens * size + rd + wr)
                for name, size in evaluator.kv_bytes_per_token.items())
    if width < 1:
        raise ValueError("单请求 KV 与 LM Head 分片无法同时放入 PIM")
    return [min(batch - start, width) for start in range(0, batch, width)]


def admitted_rounds(environment, case, params=None, warm_rounds=3):
    """params=None 跑 PD。每种实际批大小单独预规划，回放只释放已完成的 KV，权重跨批保留。"""
    b, p, d = case
    workload = dict(batch=1, prefill_len=p, decode_len=d)
    if params is None:
        evaluator = make_evaluator(environment=environment, workload=workload)
    else:
        evaluator = bifocal_evaluator(params, 0, 1, p, d, environment)
    sizes = admission_batches(evaluator, b, p, d)
    plans = {}
    if params is not None:
        for n in dict.fromkeys(sizes):
            plans[n], _ = propose((n, p, d), params, environment)
    state = evaluator.initial.clone()
    scheduler = state.scheduler
    for index in range(warm_rounds + 1):
        begin = state.now
        prefill = weight = 0
        for n in sizes:
            for i in range(n):
                evaluator.reserve(state, str(i), p, d)
            scheduler.batch = n
            if params is None:
                times, _, stats = pd_batch(evaluator, state, p, d)
            else:
                scheduler.clear_decode_context()
                times, _, stats = bifocal_batch(
                    evaluator, state, params, p, d, d, 4, save_plans=False,
                    record_traffic=True, fixed_plans=plans[n])
            prefill += times[0]
            weight += sum(row["bytes_by_transfer"].get("weight_load", 0) for row in stats)
            for i in range(n):
                assert state.kv_written_tokens[str(i)] == p + d
                evaluator.release(state, str(i))
        total = (state.now - begin) * 1000
        yield dict(round=index, sizes=sizes, total_ms=total, prefill_ms=prefill,
                   decode_ms=total - prefill, weight_B=weight)


def measure_admitted(case, name, params, environment):
    start = time.monotonic()
    rows = list(admitted_rounds(environment, case, params))
    warm = rows[1:]
    return dict(name=name, **(params or {}), sizes=rows[0]["sizes"], cold_ms=rows[0]["total_ms"],
                **{f"warm{r['round']}_ms": r["total_ms"] for r in warm},
                warm_mean_ms=mean(r["total_ms"] for r in warm),
                warm_prefill_ms=mean(r["prefill_ms"] for r in warm),
                warm_decode_ms=mean(r["decode_ms"] for r in warm),
                warm_weight_B=mean(r["weight_B"] for r in warm),
                wall_s=time.monotonic() - start)
