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


def run(retriever, corpus, queries, config, repo_dir=".", warmup=1, k=50, doc_of=None, pending=None):
    """corpus: {passage_id: text}. doc_of maps a passage id to the judged document id (default: same).
    Passages are fetched at 2*k so that k distinct documents usually remain after mapping.
    pending: passage ids still to index (default: all of corpus)."""
    timer = StageTimer()
    if hasattr(retriever, "timer"):
        retriever.timer = timer
    items = [(p, corpus[p]) for p in (corpus if pending is None else pending)]
    if items and hasattr(retriever, "upsert_many"):
        retriever.upsert_many(items, timer)
    else:
        for doc_id, text in items:
            with timer.stage("upsert"):
                retriever.upsert(doc_id, text)
    fetch = 2 * k if doc_of else k
    for query in queries[:warmup]:
        retriever.search(query["text"], fetch)
    rows = []
    for query in queries:
        with timer.stage("retrieval"):
            ranked = retriever.search(query["text"], fetch)
        if doc_of:
            ranked = list(dict.fromkeys(doc_of(p) for p in ranked))[:k]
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
    parser = argparse.ArgumentParser(description="Benchmark run: synthetic smoke set, or a public dataset.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--retriever", choices=["memory", "baseline"], default="memory")
    parser.add_argument("--dataset", choices=["miracl-fr", "miracl-en", "multihop-rag"])
    parser.add_argument("--split", choices=["tuning", "validation", "test"], default="validation")
    parser.add_argument("--max-docs", type=int, help="nested deterministic subset size (source documents)")
    parser.add_argument("--allow-final-test", action="store_true", help="only with Olivier's approval")
    parser.add_argument("--reuse-index", action="store_true",
                        help="keep the collection; index only passage ids it lacks (resume; assumes unchanged corpus)")
    parser.add_argument("--dense-model", help="V2.1 experiment: FastEmbed dense model replacing the baseline one "
                        "(own collection; SPLADE vectors copied from the baseline collection, which must be complete)")
    parser.add_argument("--sparse", choices=["splade", "bm25"], default="splade",
                        help="V2.1 experiment: sparse side of the hybrid (bm25 needs --dense-model; dense vectors are copied)")
    parser.add_argument("--only", choices=["dense", "splade", "bm25"],
                        help="V2.2 ablation: query one route of the e5 collections (needs --dense-model, --reuse-index)")
    parser.add_argument("--dense-weight", type=float,
                        help="V2.2 experiment: dense+SPLADE weighted RRF (client-side), weight of the dense route (SPLADE = 1)")
    parser.add_argument("--graph-seeds", type=int,
                        help="V2.3 experiment: expand the top N articles of the e5+SPLADE fusion through the entity graph")
    parser.add_argument("--graph-per-seed", type=int, default=5)
    parser.add_argument("--rerank-top-n", type=int,
                        help="V2.2 experiment: cross-encoder rerank of the top N of the e5+SPLADE fusion (needs --dense-model)")
    parser.add_argument("--variants", choices=["rewrite", "decompose"],
                        help="V2.4-c experiment: query rewrites (c1) or sub-questions (c2) fused by RRF (needs --dense-weight)")
    parser.add_argument("--chunk-size", type=int,
                        help="V2.2-e experiment: target chunk size in characters (default 700); own collection, SPLADE recomputed")
    args = parser.parse_args(argv)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.dataset:
        from . import datasets
        docs, queries = datasets.load(args.dataset, args.split, args.max_docs, args.allow_final_test)
        chunk = None
        if args.chunk_size:  # overlap/min/max scaled with the size (700 -> 50/100/1200)
            chunk = {"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_size // 14,
                     "min_chunk_size": args.chunk_size * 3 // 20, "max_chunk_size": args.chunk_size * 3 // 2}
        corpus, doc_of = datasets.chunk_docs(docs, chunk), datasets.doc_of
        config = {"dataset": args.dataset, "split": args.split, "max_docs": args.max_docs,
                  "source_documents": len(docs), "chunking": chunk or datasets.CHUNK}
        name = f"{args.dataset.replace('-', '_')}_{args.max_docs or 'all'}" + (f"_c{args.chunk_size}" if args.chunk_size else "")
    else:
        corpus, queries, doc_of = synthetic.CORPUS, synthetic.QUERIES, None
        config = {"profile": "smoke"}
        name = "smoke"
    pending = None
    if args.retriever == "baseline":
        from .baseline import QdrantBaseline, point_id
        if args.dense_model:
            from fastembed import TextEmbedding
            dim = next(m["dim"] for m in TextEmbedding.list_supported_models() if m["model"] == args.dense_model)
            slug = args.dense_model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
            env = {"FASTEMBED_MODEL": args.dense_model, "EMBEDDING_DIMENSION": str(dim)}
            if "e5" in slug:  # e5 models are trained with these prefixes
                env |= {"RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}
            if args.graph_seeds:
                from .graph import GraphExpand
                retriever = GraphExpand(f"rah_{name}_dense_{slug}", docs, args.graph_seeds, args.graph_per_seed, env=env)
            elif args.rerank_top_n:
                from .rerank import Reranked
                retriever = Reranked(f"rah_{name}_dense_{slug}", args.rerank_top_n, env=env)
            elif args.variants:
                from .rewrite import Rewritten
                retriever = Rewritten(f"rah_{name}_dense_{slug}", args.dense_weight or 1.0, args.variants, env=env)
            elif args.dense_weight is not None:
                from .weighted import WeightedRrf
                retriever = WeightedRrf(f"rah_{name}_dense_{slug}", args.dense_weight, env=env)
            elif args.only:
                from .oneroute import OneRoute
                suffix = "_bm25" if args.only == "bm25" else ""
                retriever = OneRoute(f"rah_{name}_dense_{slug}{suffix}", args.only, env=env,
                                     language="french" if args.dataset == "miracl-fr" else "english")
            elif args.sparse == "bm25":
                from .bm25hybrid import Bm25Baseline
                retriever = Bm25Baseline(f"rah_{name}_dense_{slug}_bm25", source=f"rah_{name}_dense_{slug}", env=env,
                                         language="french" if args.dataset == "miracl-fr" else "english")
            else:
                retriever = QdrantBaseline(f"rah_{name}_dense_{slug}", env=env,
                                           sparse_from=None if args.chunk_size else f"rah_{name}_baseline")
        else:
            retriever = QdrantBaseline(f"rah_{name}_baseline")
        have = retriever.existing_ids() if args.reuse_index else set()
        if have:
            from .baseline import check_reuse
            pending, mismatched = check_reuse(corpus, have, retriever.existing_text_hashes())
            if mismatched:
                raise RuntimeError(
                    f"existing index {retriever.collection} does not match the corpus for "
                    f"{len(mismatched)} passage(s) (e.g. {mismatched[0]}); rebuild without --reuse-index")
        else:
            retriever.reset()
        config |= {"retriever": "baseline dense+splade (qdrant rrf)", **retriever.config}
    else:
        retriever = MemoryBM25()
        config |= {"retriever": "memory-bm25 (stand-in)"}
    config["indexed_in_run"] = len(corpus) if pending is None else len(pending)
    from .resources import DATA_DIR, ResourceMonitor, container_pid, load_sheet
    with ResourceMonitor(DATA_DIR, container_pid("rah-qdrant")) as monitor:
        result = run(retriever, corpus, queries, config, repo, doc_of=doc_of, pending=pending)
    result["resources"] = monitor.summary
    if args.dataset:
        langs = {"miracl-fr": {"fr": 1.0}, "miracl-en": {"en": 1.0}, "multihop-rag": {"en": 1.0}}[args.dataset]
        result["load_sheet"] = load_sheet(args.dataset, docs, corpus, langs)
    if not args.dataset:
        result["lifecycle_problems"] = lifecycle_check(retriever, synthetic.CORPUS,
                                                       synthetic.DELETED, synthetic.MODIFIED)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({"means": result["means"], "lifecycle_problems": result.get("lifecycle_problems")}))
    return 1 if result.get("lifecycle_problems") else 0


if __name__ == "__main__":
    sys.exit(main())
