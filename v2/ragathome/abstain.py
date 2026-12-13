"""V2.4-b: abstention by retrieval-score threshold (no LLM). MultiHop-RAG only (MIRACL has no unanswerable questions).

Per query: top-1 dense cosine (e5), top-1 SPLADE score, top-1 native RRF score (Qdrant fusion), from the e5 collection.
Step 1 `scores`: compute and store for a split. Step 2 `evaluate`: thresholds chosen on tuning (false refusal <= 0.10
on answerable queries), the signal with best tuning AUROC applied once on validation.
"""
import argparse
import json
import os
import random

from . import datasets
from .oneroute import OneRoute

COL = "rah_multihop_rag_all_dense_multilingual_e5_large"
ENV = {"FASTEMBED_MODEL": "intfloat/multilingual-e5-large", "EMBEDDING_DIMENSION": "1024",
       "RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}
SIGNALS = ("dense", "splade", "rrf")


def scores(split, out):
    from qdrant_client import models
    r = OneRoute(COL, "dense", env=ENV)
    c = r._client()
    _, queries = datasets.load("multihop-rag", split, None, False)
    rows = []
    for q in queries:
        d = r._search._get_dense_embedding(os.environ["RAH_QUERY_PREFIX"] + q["text"])
        s = r._search._get_sparse_embedding(q["text"])
        sv = models.SparseVector(indices=s["indices"], values=s["values"])
        top = lambda **kw: (c.query_points(COL, limit=1, **kw).points or [None])[0]
        pd, ps = top(query=d, using="dense"), top(query=sv, using="sparse")
        pr = top(prefetch=[models.Prefetch(query=d, using="dense", limit=100), models.Prefetch(query=sv, using="sparse", limit=100)],
                 query=models.FusionQuery(fusion=models.Fusion.RRF))
        rows.append({"id": q["id"], "case": q["case"], "answerable": bool(q["relevant"]),
                     "dense": pd.score, "splade": ps.score, "rrf": pr.score})
    json.dump(rows, open(out, "w"))
    print(split, len(rows))


def auroc(pos, neg):
    """P(score of answerable > score of unanswerable), ties 0.5."""
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def threshold(ans_scores, max_false_refusal=0.10):
    """Largest threshold such that <= 10 % of answerable queries fall strictly below it."""
    v = sorted(ans_scores)
    return v[int(max_false_refusal * len(v))]


def boot(rows, sig, thr, n=2000, seed=0):
    rnd, res = random.Random(seed), []
    for _ in range(n):
        s = [rows[rnd.randrange(len(rows))] for _ in rows]
        a = [x for x in s if x["answerable"]]
        u = [x for x in s if not x["answerable"]]
        res.append((sum(x[sig] < thr for x in u) / len(u), sum(x[sig] < thr for x in a) / len(a)))
    q = lambda i: [sorted(r[i] for r in res)[int(p * n)] for p in (0.025, 0.975)]
    return {"abstain_ci95": q(0), "false_refusal_ci95": q(1)}


def evaluate():
    T = json.load(open("results/abstain/scores-tuning.json"))
    V = json.load(open("results/abstain/scores-validation.json"))
    out = {"tuning": {}}
    for sig in SIGNALS:
        a = [x[sig] for x in T if x["answerable"]]
        u = [x[sig] for x in T if not x["answerable"]]
        thr = threshold(a)
        out["tuning"][sig] = {"auroc": auroc(a, u), "threshold": thr,
                              "abstain_on_unanswerable": sum(v < thr for v in u) / len(u), "false_refusal": sum(v < thr for v in a) / len(a)}
    best = max(SIGNALS, key=lambda s: out["tuning"][s]["auroc"])
    thr = out["tuning"][best]["threshold"]
    a = [x for x in V if x["answerable"]]
    u = [x for x in V if not x["answerable"]]
    out["best_signal_on_tuning"] = best
    out["validation"] = {"signal": best, "threshold": thr, "n_answerable": len(a), "n_unanswerable": len(u),
                         "auroc": auroc([x[best] for x in a], [x[best] for x in u]),
                         "abstain_on_unanswerable": sum(x[best] < thr for x in u) / len(u),
                         "false_refusal": sum(x[best] < thr for x in a) / len(a),
                         **boot(V, best, thr),
                         "false_refusal_by_case": {c: sum(x[best] < thr for x in a if x["case"] == c) / sum(1 for x in a if x["case"] == c)
                                                   for c in ("inference_query", "comparison_query", "temporal_query")}}
    out["validation_other_signals_informational"] = {s: auroc([x[s] for x in a], [x[s] for x in u]) for s in SIGNALS}
    json.dump(out, open("results/abstain/summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["scores", "evaluate"])
    p.add_argument("--split", choices=["tuning", "validation"])
    a = p.parse_args()
    os.makedirs("results/abstain", exist_ok=True)
    scores(a.split, f"results/abstain/scores-{a.split}.json") if a.step == "scores" else evaluate()
