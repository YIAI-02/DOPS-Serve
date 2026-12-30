"""Arrival-driven, decode-first continuous batching."""
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_ms: float
    input_length: int
    output_length: int

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a nonempty string")
        if not math.isfinite(self.arrival_ms) or self.arrival_ms < 0:
            raise ValueError("arrival_ms must be finite and nonnegative")
        if any(type(n) is not int or n < 1 for n in (self.input_length, self.output_length)):
            raise ValueError("Positive integer input_length and output_length required")


def synthetic(count, seed):
    rng = random.Random(seed)
    arrival = 0.0
    for i in range(count):
        yield Request(f"r{i}", arrival, rng.randint(1, 384), rng.randint(1, 16))
        arrival += rng.expovariate(1 / 2)


@dataclass(frozen=True)
class Row:
    request_id: str
    history: int
    tokens: int
    output: bool


def microbatches(rows, limit):
    """Keep the scheduler's order and never split one request across microbatches."""
    count = min(limit, len(rows))
    size, extra = divmod(len(rows), count)
    start = 0
    for i in range(count):
        stop = start + size + (i < extra)
        yield rows[start:stop]
        start = stop


class RequestScheduler:
    def __init__(self, trace, batch=16, budget=512, chunk=128):
        self.pending = sorted(trace, key=lambda r: r.arrival_ms)
        if not self.pending or len({r.request_id for r in self.pending}) != len(self.pending):
            raise ValueError("Expected nonempty trace with unique request IDs")
        if min(batch, budget, chunk) < 1:
            raise ValueError("Batch, token budget and chunk must be positive")
        self.batch, self.budget, self.chunk = batch, budget, chunk
        self.history = {r.request_id: 0 for r in self.pending}
        self.first = {}
        self.results = []

    def select(self, now):
        ready = []
        for r in self.pending:
            if r.arrival_ms * 1000 > now:
                break
            ready.append(r)
        # Finish active prompts before admitting new prompts of equal priority.
        def priority(r):
            n = self.history[r.request_id]
            return 0 if n >= r.input_length else (1 if n else 2)

        rows = []
        remaining = self.budget
        for r in sorted(ready, key=priority)[:self.batch]:
            before = self.history[r.request_id]
            prompt = r.input_length - before
            q = min(self.chunk, remaining, prompt) if prompt > 0 else 1
            rows.append(Row(r.request_id, before, q, q >= prompt))
            remaining -= q
            if not remaining:
                break
        return rows

    def complete(self, rows, end):
        finished = set()
        current = {r.request_id: r for r in self.pending}
        for row in rows:
            rid = row.request_id
            r = current[rid]
            self.history[rid] += row.tokens
            if row.output:
                self.first.setdefault(rid, end)
            if self.history[rid] == r.input_length + r.output_length - 1:
                first = self.first[rid]
                self.results.append(dict(request_id=rid, outputs=r.output_length,
                                         ttft_us=first - 1000*r.arrival_ms,
                                         tpot_us=(end-first)/(r.output_length-1) if r.output_length > 1 else None,
                                         e2e_us=end - 1000*r.arrival_ms, finish_us=end))
                finished.add(rid)
        self.pending = [r for r in self.pending if r.request_id not in finished]
        return finished
