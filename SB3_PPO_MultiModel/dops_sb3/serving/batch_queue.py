"""RLPlace PP4 batch queue. Submission advances logical offsets only."""
from collections import Counter, deque
from math import inf

from .request_scheduler import RequestScheduler, Row, microbatches


NATIVE = dict(batch=16, budget=512, chunk=128, warm=True,
              pipeline=dict(mode="continuous", max_inflight=4, pd="same_batch"))


def require_native(serving):
    if serving != NATIVE:
        raise ValueError("System 2 scale requires native V1 PP4 and same-batch PD. Regenerate fixed baselines.")


class BatchQueue(RequestScheduler):
    def __init__(self, trace, serving, *, pd=False, plan=None):
        super().__init__(trace, **{k:serving[k] for k in ("batch","budget","chunk")})
        cfg = serving["pipeline"]
        self.mode = cfg["mode"]
        if self.mode == "continuous":
            require_native(serving)
        elif self.mode not in ("whole","wave"):
            raise ValueError("Unknown pipeline mode")
        self.depth = cfg["max_inflight"]
        # 仅保留旧版整批和批内回放的阶段拆分。正式路径的调度器不区分策略。
        self.legacy_split = pd and self.mode != "continuous"
        self.origin = self.now = self.pending[0].arrival_ms*1000
        self.by_id = {r.request_id:r for r in self.pending}
        self.running = {}
        self.scheduled = self.history.copy()
        self.logical_blocks = {}
        self.flights = deque()
        self.parts = deque()
        self.split_wait = []
        self.outstanding = Counter()
        self.inflight_tokens = Counter()
        self.cancelled = set()
        self.rebuild = {}
        self.issued = 0
        self.peak_flights = self.peak_running = 0
        self.empty = self.deferred = 0
        self.idle = Counter()
        self.plan = deque(plan) if plan is not None else None

    def decode(self, rows):
        return {r.request_id for r in rows if r.history >= self.by_id[r.request_id].input_length}

    def has_prompt(self):
        # 策略按可调度的逻辑请求集合判阶段，不能把一个混批拆成的纯 Decode 子批当成新段。
        # 已交给流水线的最后一块输入不阻止其他请求进入 Decode 段。
        for r in self.pending:
            k = r.request_id
            if (r.arrival_ms*1000 <= self.now and (k in self.running or len(self.running)<self.batch)
                    and self.scheduled[k]<self.rebuild.get(k,r.input_length)):
                return True
        return False

    def _row(self, r, budget):
        k = r.request_id
        n, done = self.scheduled[k], self.history[k]
        if k in self.cancelled:
            return None
        # 与非异步 V1 一致。中间 prompt 的 token 已知，可以继续发。
        # 最后一个 prompt 或 decode 的输出必须从末段返回，才有下一个输入。
        target = self.rebuild.get(k, r.input_length)
        if n < target:
            size = min(target-n, budget, self.chunk)
            return Row(k, n, size, k not in self.rebuild and n+size == target)
        if k not in self.rebuild and n == done:
            return Row(k, n, 1, True)
        return None

    def _select(self):
        ready = [r for r in self.pending if r.arrival_ms*1000 <= self.now and r.request_id not in self.cancelled]
        if self.plan is not None:
            if not self.plan:
                return []
            lookup = {r.request_id:r for r in ready}
            part = self.plan[0]
            ids = {r.request_id for r in part}
            if (len(ids) != len(part) or len(part) > self.batch or sum(r.tokens for r in part) > self.budget
                    or len(ids.union(self.running)) > self.batch):
                raise ValueError("Fixed plan violates scheduler limits")
            if any(r.request_id not in lookup or self._row(lookup[r.request_id],r.tokens) != r for r in part):
                return []
            return part
        running = list(self.running.values())
        if self.mode != "continuous":
            running.sort(key=lambda r:self.scheduled[r.request_id] < r.input_length)
        waiting = [r for r in ready if r.request_id not in self.running]
        rows, left = [], self.budget
        for r in running + waiting[:self.batch-len(running)]:
            row = self._row(r, left)
            if row:
                rows.append(row)
                left -= row.tokens
                if not left:
                    break
        return rows

    def _candidate(self):
        if len(self.flights) >= self.depth:
            return []
        if self.parts:
            return self.parts[0]
        if self.mode != "continuous" and self.flights:
            return []
        if self.split_wait:
            rows, self.split_wait = self.split_wait, []
        else:
            rows = self._select()
            if not rows:
                return []
            if self.legacy_split and self.plan is None:
                dec = self.decode(rows)
                if 0 < len(dec) < len(rows):
                    self.split_wait = [r for r in rows if r.request_id not in dec]
                    rows = [r for r in rows if r.request_id in dec]
        if self.mode == "wave" and self.plan is None:
            self.parts.extend(microbatches(rows, 4))
        else:
            self.parts.append(rows)
        return self.parts[0]

    def submit(self, rows, run):
        # 试排失败时不动队列、进度、动作计数或逻辑块。重试沿用同一候选。
        job = run(rows, self.now, self.decode(rows))
        if job is None:
            self.deferred += 1
            return False
        self.parts.popleft()
        if self.plan is not None:
            self.plan.popleft()
        for r in rows:
            k = r.request_id
            self.running[k] = self.by_id[k]
            self.scheduled[k] += r.tokens
            self.logical_blocks[k] = (self.scheduled[k]+15)//16
            self.outstanding[k] += 1
            self.inflight_tokens[k] += r.tokens
        self.flights.append(job)
        self.issued += 1
        self.peak_running = max(self.peak_running,len(self.running))
        self.peak_flights = max(self.peak_flights,len(self.flights))
        return True

    def _release(self, ids):
        for k in ids:
            self.running.pop(k, None)
            self.logical_blocks.pop(k, None)
            self.outstanding.pop(k, None)
            self.inflight_tokens.pop(k, None)

    def cancel(self, rid):
        self.cancelled.add(rid)
        self.pending = [r for r in self.pending if r.request_id != rid]
        self.parts = deque(part for rows in self.parts if (part := [r for r in rows if r.request_id != rid]))
        self.split_wait = [r for r in self.split_wait if r.request_id != rid]
        if not self.outstanding[rid]:
            self._release({rid})
            return {rid}
        return set()

    def preempt(self, rid):
        # 仅支持在该请求无在途读写时主动重算。逻辑输出进度和首 token 时间不回退。
        if (self.outstanding[rid] or self.split_wait or not self.history[rid]
                or self.plan is not None or (self.parts and self.mode != "continuous")):
            raise ValueError("Preempt only between submissions of a quiescent request")
        self.parts.clear()
        self._release({rid})
        self.rebuild[rid] = self.history[rid]
        self.scheduled[rid] = 0

    def _retire(self, job):
        live, freed = [], set()
        for row in job.rows:
            k = row.request_id
            self.outstanding[k] -= 1
            self.inflight_tokens[k] -= row.tokens
            if k in self.cancelled:
                if not self.outstanding[k]:
                    freed.add(k)
            elif k in self.rebuild:
                if row.history + row.tokens == self.rebuild[k]:
                    del self.rebuild[k]
            else:
                assert row.history == self.history[k]
                live.append(row)
        freed.update(self.complete(live,job.end))
        self._release(freed)
        return freed

    def next_rows(self, retire):
        while self.pending or self.flights:
            while self.flights and self.flights[0].end <= self.now:
                job = self.flights.popleft()
                retire(job, self._retire(job))
            if not self.pending and not self.flights:
                break
            rows = self._candidate()
            if rows:
                return rows
            self.empty += 1
            end = self.flights[0].end if self.flights else inf
            arrival = min((r.arrival_ms*1000 for r in self.pending if r.arrival_ms*1000 > self.now),default=inf)
            if len(self.flights) >= self.depth or (self.mode != "continuous" and self.flights):
                arrival = inf
            future = min(end,arrival)
            if future == inf:
                raise ValueError("No eligible requests or impossible fixed plan")
            reason = ("arrival" if not self.flights else "queue_full" if len(self.flights)>=self.depth
                      else "drain" if self.mode!="continuous" else "dependency")
            self.idle[reason] += future-self.now
            self.now = future
        if self.plan:
            raise ValueError("Fixed plan still has unconsumed rows")
        return []
