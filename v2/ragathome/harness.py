"""Benchmark harness. A retriever provides upsert(id, text), delete(id), search(query, k)."""
import argparse
import json
import os
import sys

from . import metrics, synthetic
from .bm25 import MemoryBM25
from .decision import decide
from .manifest import build_manifest
from .timing import StageTimer


def run(retriever, corpus, queries, config, repo_dir=".", warmup=1, k=50):
    timer = StageTimer()
    if hasattr(retriever, "upsert_many"):
        retriever.upsert_many(list(corpus.items()), timer)
    else:
        for doc_id, text in corpus.items():
            with timer.stage("upsert"):
                retriever.upsert(doc_id, text)
    for query in queries[:warmup]:
        retriever.search(query["text"], k)
    rows = []
    for query in queries:
        with timer.stage("retrieval"):
            ranked = retriever.search(query["text"], k)
        relevant = query["relevant"]
        row = {"id": query["id"], "case": query.get("case"), "ranked": ranked}
        if relevant:  # unanswerable queries are judged on generation, not retrieval
            row.update(ndcg10=metrics.ndcg_at(ranked, relevant), recall50=metrics.recall_at(ranked, relevant),
                       mrr=metrics.mrr(ranked, relevant))
        rows.append(row)
    scored = [r for r in rows if "ndcg10" in r]
    means = {m: sum(r[m] for r in scored) / len(scored) if scored else None
             for m in ("ndcg10", "recall50", "mrr")}
    return {"manifest": build_manifest(corpus, config, repo_dir), "means": means,
            "scored_queries": len(scored), "unscored_queries": len(rows) - len(scored),
            "timings": timer.summary(), "queries": rows}


def lifecycle_check(retriever, corpus, deleted, modified):
    """Returns a list of violations (empty = passed). Retriever must already hold corpus."""
    problems = []
    for doc_id in deleted:
        retriever.delete(doc_id)
    for doc_id, text in modified.items():
        retriever.upsert(doc_id, text)
    for doc_id in deleted:
        if doc_id in retriever.search(corpus[doc_id], len(corpus)):
            problems.append(f"deleted document still returned: {doc_id}")
    for doc_id, text in modified.items():
        if retriever.search(text, len(corpus)).count(doc_id) != 1:
            problems.append(f"modified document missing or duplicated: {doc_id}")
    return problems


def compare(baseline, candidate, metric="ndcg10"):
    for key in ("sha256", "documents"):
        if baseline["manifest"]["corpus"][key] != candidate["manifest"]["corpus"][key]:
            raise ValueError("runs use different corpora")
    pick = lambda res: {r["id"]: r[metric] for r in res["queries"] if metric in r}
    return decide(pick(baseline), pick(candidate))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic smoke run.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--retriever", choices=["memory", "baseline"], default="memory")
    args = parser.parse_args(argv)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.retriever == "baseline":
        from .baseline import QdrantBaseline
        retriever = QdrantBaseline("rah_smoke_baseline")
        retriever.reset()
        config = {"retriever": "baseline dense+splade (qdrant rrf)", "profile": "smoke", **retriever.config}
    else:
        retriever = MemoryBM25()
        config = {"retriever": "memory-bm25 (stand-in)", "profile": "smoke"}
    result = run(retriever, synthetic.CORPUS, synthetic.QUERIES, config, repo)
    result["lifecycle_problems"] = lifecycle_check(retriever, synthetic.CORPUS,
                                                   synthetic.DELETED, synthetic.MODIFIED)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({"means": result["means"], "lifecycle_problems": result["lifecycle_problems"]}))
    return 1 if result["lifecycle_problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
