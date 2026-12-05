"""Per-stage timings and percentiles."""
import math
import time
from collections import defaultdict
from contextlib import contextmanager


def percentile(values, pct):
    """Nearest-rank percentile; None for no data."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


class StageTimer:
    def __init__(self):
        self.samples = defaultdict(list)

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.samples[name].append(time.perf_counter() - start)

    def summary(self):
        return {name: {"count": len(v), "total_s": sum(v),
                       "p50_s": percentile(v, 50), "p95_s": percentile(v, 95)}
                for name, v in self.samples.items()}
