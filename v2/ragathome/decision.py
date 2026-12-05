"""KEEP / REVERT / INCONCLUSIVE from paired per-query scores (bootstrap 95% interval)."""
import random


def decide(baseline, candidate, max_drop=0.01, resamples=2000, seed=0):
    """Non-inferiority gate: KEEP if the interval of the mean delta stays above
    -max_drop, REVERT if it stays below, otherwise INCONCLUSIVE. KEEP means
    "no unacceptable regression", not "proven better"."""
    if set(baseline) != set(candidate):
        raise ValueError("baseline and candidate must score the same queries")
    if not baseline:
        raise ValueError("no queries")
    deltas = [candidate[q] - baseline[q] for q in sorted(baseline)]
    n = len(deltas)
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(resamples))
    low, high = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    if low >= -max_drop:
        verdict = "KEEP"
    elif high < -max_drop:
        verdict = "REVERT"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "mean_delta": sum(deltas) / n, "ci95": [low, high], "queries": n}
