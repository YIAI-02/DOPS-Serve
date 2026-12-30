"""按 Het-Infer 行、工作区和缓存执行一次 forward，复用 Fast 的 TP4 算子计时。"""
from collections import Counter
from copy import copy

from .device_timeline import Hardware, Timeline
from .request_scheduler import microbatches


PROJECTIONS = ("Q", "K", "V", "O", "W1", "W2", "W3")


class Forward:
    def __init__(self, evaluator):
        self.hw = Hardware.from_evaluator(evaluator)
        self.nodes = evaluator.compiler.dag.nodes
        self.cost = evaluator.initial.scheduler.cost
        devices = evaluator.initial.scheduler.cluster.devices
        self.devices = devices[self.hw.npus[0]], devices[self.hw.pims[0]]
        self.shape = evaluator.shape
        self.per_request = self.cost.fast_model.get("attention_per_request", False)
        self.cycles = self.cost.fast_model.get("serving_cycles")
        self.matched = self.cost.fast_model.get("system1_profile", False)
        self.qk_norm = self.nodes["L0_Q_s0"].attrs.get("qk_norm", False)

    def validate_pipeline(self, workloads, serving):
        # 只有单批顺序过段、各段能容纳完整双侧常驻副本时才允许折叠时钟。
        # 多微批分别维护各段的时钟。按层标识权重和 KV，仍需逐段验证容量上界。
        if type(self.hw.microbatches) is not int or self.hw.microbatches < 1:
            raise ValueError("pipeline.microbatches must be a positive integer")
        if serving.get("budget",512) > 512 or serving.get("chunk",128) > 128 or any(
                (max(r["input_length"]+r["output_length"] for r in w["requests"]) > 8192
                 if "requests" in w and serving.get("pipeline") else
                 w["batch"] > 16 or w["prefill_len"]+w["decode_len"] > 8192) for w in workloads):
            raise ValueError("The scale profile requires batch <=16, total length <=8192, budget <=512 and chunk <=128")
        hw, s = self.hw, self.shape
        h, q, kv = s.dim, s.n_heads*s.head_dim, s.n_kv_heads*s.head_dim
        for ranks, size in ((hw.npu_tp,hw.npu_bytes), (hw.tp,hw.pim_bytes)):
            weights = 2*(2*h*q + 2*h*kv + 3*h*s.ffn_dim)//ranks + 8*h
            cache = 4*kv*16*8192//ranks
            arena = 2*512*(4*h + 3*s.ffn_dim//ranks) + 2*8192*(640*(s.n_heads//ranks)+128)
            if serving.get("pipeline"):
                # 每跳最多各有 depth 份收、发残差，按每个 rank 存整份保守预留。
                arena += 2*serving["pipeline"]["max_inflight"]*2*512*h
            if (weights+cache)*hw.layers_per_stage + hw.embedding_bytes//ranks + arena > size:
                raise ValueError("Per-stage weight, KV and workspace bound exceeds device capacity")

    def measured_us(self, op, side, m):
        """TP4 仿真周期已含内核执行开销。表外大矩阵仍走原来的 Roofline。"""
        if not self.cycles:
            return None
        dev = self.devices[side]
        table = self.cycles[str(self.shape.dim)][dev.type]
        values = table.get("W1" if op == "W3" else op)
        if not values:
            return None
        lo, hi = self.cycles["tokens"]
        if op == "LM_HEAD":
            return values[0] / (1000*dev.freq_ghz) if m == lo else None
        if m > hi and op in PROJECTIONS:
            return None
        count = values[0] + (values[1]-values[0])*max(0, m-lo)/(hi-lo)
        us = count / (1000*dev.freq_ghz)
        if self.matched and op in ("LN", "Add", "SwiGLU"):
            us += self.cost.fast_model["launch_us"][dev.type]
        return us

    def workspace(self, rows, action):
        for side in sorted(set(action)):
            yield side, self.workspace_bytes(rows, side, side == action[3], side == action[4], side == action[8])

    def workspace_bytes(self, rows, side, qk, sv, head):
        m = sum(r.tokens for r in rows)
        outputs = sum(r.output for r in rows)
        s = self.shape
        h, q, kv = s.dim, s.n_heads * s.head_dim, s.n_kv_heads * s.head_dim
        parts = len(self.hw.devices(side))
        size = 2*m*(4*h + max(2*q+2*kv, 3*s.ffn_dim)//parts)
        if qk or sv:
            if self.hw.npu_tp == 1 and not self.per_request:
                p = max((r.history+r.tokens+127)//128*128 for r in rows)
                scratch = 8*p*q + p*p if side == 0 else 0
            else:
                areas = [r.tokens*(r.history+r.tokens) for r in rows]
                heads = s.n_heads//parts
                scratch = 2*heads*sum(areas)
                if qk:
                    scratch += max(2*n*(heads + int(r.tokens > 1)) for n, r in zip(areas, rows))
            size = max(size, 2*m*(2*h+2*q//parts) + scratch)
        head = 2*outputs*(h + s.vocab_size//parts) if head else 0
        return max(size, head)

    def profile(self, rows, decode, *, individual=False):
        hw = self.hw
        groups = Counter((r.tokens, r.history, r.request_id in decode) for r in rows)
        is_decode = len(decode) == len(rows)
        timings = {}
        self.cost.configure_requests("decode" if is_decode else "prefill", ())

        def stage(node, dev, b, seq, phase, size):
            mem, compute, launch = self.cost._fast_stage(node, dev, b, seq, phase, size)
            return 1e6 * (max(mem, compute) + launch)

        def profile(op, side, m, row=None):
            # 使用与固定批一致的分片形状和 LUT。System 1 的四个逻辑 NPU 分片串行。
            key = op, side, m, row
            if key in timings:
                return timings[key]
            sharded = op not in ("LN", "Add")
            suffix = "_s0" if sharded else ""
            name = {"W1":"FFN_W1", "W3":"FFN_W3", "W2":"FFN_W2", "Add":"Add1"}.get(op, op)
            node = self.nodes[("" if op == "LM_HEAD" else "L0_") + name + suffix]
            dev = self.devices[side]
            repeats = hw.tp // len(hw.devices(side)) if sharded and not individual else 1
            with self.cost.regular_primitive():
                if op in ("QK", "Softmax", "SV"):
                    node = copy(node)
                    node.attrs = dict(node.attrs)
                    us = 0
                    # PyTorchSim 和 ATLAS 逐请求计算完整矩形，因果掩码在 Softmax 中应用。
                    if self.per_request:
                        node.attrs.update(causal=False, read_current_kv=True)
                    for (n, past, dec), count in (groups.items() if row is None else [(row, 1)]):
                        node.attrs.update(kv_len=past+n, query_start=past)
                        b = 1 if self.per_request else count
                        # 历史 K/V 的本地读取，与缺页引起的跨设备传输分开计。
                        read = 0 if op == "Softmax" else 2*b*past*node.attrs["kv_dim"]
                        if self.per_request and op == "Softmax" and n > 1:
                            read += 2*n*(past+n)
                        us += (count//b)*stage(node, dev, b, past+n if dec else n, "decode" if dec else "prefill", read)
                else:
                    us = self.measured_us(op, side, m)
                    # 小批次 Decode 已有更密的向量表，保留 BS=1/4/8/16 的差异。
                    if (self.cycles and not self.matched and side == 0 and op in PROJECTIONS
                            and m > self.cycles["tokens"][-1]):
                        # 128 行已计权重和启动。超出的行只加增量计算和激活读写的 Roofline。
                        hi = self.cycles["tokens"][-1]
                        mem, compute, _ = self.cost._fast_stage(node, dev, 1, m-hi, "prefill", 0)
                        us = self.measured_us(op, side, hi) + 1e6*max(mem, compute)
                    elif us is None or (is_decode and op in ("LN", "SwiGLU")):
                        us = stage(node, dev, m if is_decode else 1, 1 if is_decode else m,
                                   "decode" if is_decode else "prefill", node.weight_size)
                    # 原版 Bifocal 按原 DAG 节点汇总，连续批次执行时按依赖拆开。
                    if individual and self.cycles and op in ("Q", "K"):
                        us += self.measured_us(op+"_norm_rope", side, m)
                    if individual and self.cycles and op in ("O", "W2"):
                        us += self.measured_us("Reduce", side, m)
            timings[key] = us*repeats, node.weight_size*repeats
            return timings[key]

        return profile

    def execute(self, rows, action, memory, now, decode):
        hw = self.hw
        tl = Timeline(hw, now)
        if hw.stages == 1:
            # PD 仅在执行层分组。共用时钟和缓存，两个子图从同一批的入口时间开始。
            groups = [(rows, action)]
            if action is None:
                groups = [([r for r in rows if (r.request_id in decode) == bool(side)], (side,)*9)
                          for side in (1, 0)]
            for part, bits in groups:
                if not part:
                    continue
                for side, size in self.workspace(part, bits):
                    memory.activate(side, size, tl)
                dec = decode if part is rows else decode.intersection(r.request_id for r in part)
                self._execute(part, bits, memory, now, dec, tl)
            return tl

        parts = list(microbatches(rows, hw.microbatches))
        # 各段有独立的工作区，同一段的微批依次复用。管理器按同编号 rank 汇总。
        arenas = [dict(self.workspace(part, action)) for part in parts]
        for side in arenas[0]:
            memory.activate(side, hw.stages * max(a[side] for a in arenas), tl)
        profiles = {}
        for part in parts:
            tl.enter_stage(0, now)
            dec = decode.intersection(r.request_id for r in part)
            key = tuple((r.tokens, r.history, r.request_id in dec) for r in part)
            if key not in profiles:
                profiles[key] = self.profile(part, dec)
            self._execute(part, action, memory, tl.fence, dec, tl, profiles[key])
            tl.leave_stage()
            tl.completions.append((part, tl.end))
        return tl

    def _execute(self, rows, action, memory, now, decode, tl, profile=None, *, stages=None, stage_only=False):
        hw, s = self.hw, self.shape
        q, k, v, qk, sv, o, w1, w3, w2 = action
        tokens = sum(r.tokens for r in rows)
        outputs = sum(r.output for r in rows)
        width, hidden = s.n_heads*s.head_dim, s.dim
        if profile is None:
            profile = self.profile(rows, decode)

        def run(op, side, m, ready, weight=None, row=None):
            us, size = profile(op, side, m, row)
            if size:
                # Fast 把 Q/K Norm 算入投影，驻留仍按 Het-Infer 分开两组权重。
                qk_proj = op in ("Q", "K")
                norm = 4*s.head_dim if qk_proj and self.qk_norm else 0
                repeats = hw.tp // len(hw.devices(side))
                dates = memory.weight(side, (layer, weight or op), size - norm*repeats, ready, tl)
                end = max(tl.run(d, date, us) for d, date in dates.items())
                if norm:
                    dates = memory.weight(side, (layer, op+"_NORM"), norm, end, tl)
                    end = max(dates.values())
                if qk_proj and self.cycles:
                    extra = self.measured_us(op+"_norm_rope", side, m) * repeats
                    end = max(tl.run(d, end, extra) for d in hw.devices(side))
            else:
                end = max(tl.run(d, ready, us) for d in hw.devices(side))
            if op in ("O", "W2"):
                end = tl.reduce(2*m*hidden, end, side)
                if self.cycles:
                    extra = self.measured_us("Reduce", side, m) * repeats
                    end = max(tl.run(d, end, extra) for d in hw.devices(side))
            return end

        def move(src, dst, n, ready, split=False):
            return tl.move(src, dst, 2*n, ready, "activation", split=split)

        residual, prev = now, q
        first = tl.stage*hw.layers_per_stage if stage_only else 0
        stop = min(first+hw.layers_per_stage,s.layer_num) if stage_only else s.layer_num
        for layer in range(first,stop):
            if stages is not None:
                memory = stages[tl.stage]
            z = run("LN", prev, tokens, residual, "ATTN_NORM")
            inputs = {d:move(prev, d, tokens*hidden, z) for d in dict.fromkeys((q,k,v))}
            query = move(q, qk, tokens*width, run("Q", q, tokens, inputs[q]), True)
            keys = run("K", k, tokens, inputs[k])
            memory.kv.append(k, layer, "K", rows, tl)
            keys = memory.kv.ensure(qk, layer, "K", rows, keys, tl)
            values = run("V", v, tokens, inputs[v])
            memory.kv.append(v, layer, "V", rows, tl)
            values = memory.kv.ensure(sv, layer, "V", rows, values, tl)
            # QK 和 SV 分处两侧时，下一条请求的 QK 可以和上一条的 SV 重叠。
            for r in (rows if self.per_request else (None,)):
                row = (r.tokens, r.history, r.request_id in decode) if r else None
                score = run("QK", qk, tokens, max(query, keys), row=row)
                score = run("Softmax", qk, tokens, score, row=row)
                if qk != sv:
                    score = max(tl.move(qk, sv, 2*s.n_heads*x.tokens*(x.history+x.tokens), score,
                                        "attention_scores") for x in ((r,) if r else rows))
                ctx = run("SV", sv, tokens, max(score, values), row=row)
            memory.kv.unpin()
            proj = run("O", o, tokens, move(sv, o, tokens*width, ctx, True))
            # 最后一层只对实际出 token 的请求执行 FFN 和输出投影。
            m = outputs if layer == s.layer_num-1 else tokens
            if not m:
                return
            skip = run("Add", o, m, max(proj, move(prev, o, m*hidden, residual)))
            z = run("LN", o, m, skip, "FFN_NORM")
            inputs = {d:move(o, d, m*hidden, z) for d in dict.fromkeys((w3,w1))}
            up = run("W3", w3, m, inputs[w3])
            gate = run("W1", w1, m, inputs[w1])
            act = run("SwiGLU", w1, m, max(gate, move(w3, w1, m*s.ffn_dim, up, True)))
            down = run("W2", w2, m, move(w1, w2, m*s.ffn_dim, act, True))
            residual = run("Add", w2, m, max(down, move(o, w2, m*hidden, skip)))
            if not stage_only and hw.stages > 1 and layer+1 < s.layer_num and (layer+1) % hw.layers_per_stage == 0:
                residual = tl.handoff(2*m*hidden, residual)
            prev = w2
        if stop < s.layer_num:
            return
        layer = -1
        z = run("LN", w2, outputs, residual, "FINAL_NORM")
        run("LM_HEAD", w2, outputs, z)
