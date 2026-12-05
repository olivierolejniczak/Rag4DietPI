"""Retrieval metrics. `relevant` maps doc id -> positive gain."""
import math


def _unique(ranked):
    return list(dict.fromkeys(ranked))


def ndcg_at(ranked, relevant, k=10):
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(_unique(ranked)[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def recall_at(ranked, relevant, k=50):
    return len(set(_unique(ranked)[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def mrr(ranked, relevant):
    return next((1 / (i + 1) for i, d in enumerate(_unique(ranked)) if d in relevant), 0.0)
