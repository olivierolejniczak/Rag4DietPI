"""V2.4 experiment: end-to-end answer budget per local LLM tier (llama-swap), retrieval frozen at the V2.2 reference.

Calls the unmodified lib/generation.generate_answer (citations on, 5 chunks). Validation split only.
Questions (seeded): MultiHop 20 inference + 20 comparison + 20 temporal + 20 null, MIRACL-FR 20 (latency / citations only).
Scoring without an LLM judge: gold answer normalised and found in the answer (yes/no: first word); abstention via
lib is_non_answer; citation checks parse [n] markers. Time-to-first-token is NOT measured (non-streaming helper).
"""
import argparse
import json
import os
import random
import re
import sys
import time

from . import datasets
from .baseline import LIB_DIR
from .timing import percentile

SEED = 20261212
TIERS = {"quick": "rag-quick", "default": "rag-default", "deep": "rag-deep"}
QUOTA = [("multihop-rag", "inference_query", 20), ("multihop-rag", "comparison_query", 20),
         ("multihop-rag", "temporal_query", 20), ("multihop-rag", "null_query", 20), ("miracl-fr", None, 20)]
TOP_CHUNKS = 5
MAX_TOKENS = 300
STRICT = ('Answer in one short sentence. If the question asks yes or no, begin with "Yes" or "No". '
          'If the documents do not contain the answer, reply exactly: Insufficient information.')


CITE = ("Answer using only the numbered documents. After each sentence, cite the single document that supports it as [n]. "
        "Do not group citations. If a document does not support a claim, do not write it. "
        "If the documents do not contain the answer, reply exactly: Insufficient information.")


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def exact(gold, answer):
    g, a = norm(gold), norm(answer)
    if g in (["yes"], ["no"]):
        return bool(a) and a[0] == g[0]
    return any(a[i:i + len(g)] == g for i in range(len(a) - len(g) + 1)) if g else False


AUDIT_SEED = "audit-v25-gen-20261214"
AUDIT_QUOTA = [("inference_query", 34), ("comparison_query", 33), ("temporal_query", 33)]


def audit_sample(used_path="results/answer/v24a-default.jsonl"):
    """V2.5 citation audit: 100 answerable MultiHop validation questions never used by V2.4-a (same ids excluded)."""
    used = {json.loads(l)["id"] for l in open(used_path)}
    _, queries = datasets.load("multihop-rag", "validation", None, False)
    out = []
    for case, n in AUDIT_QUOTA:
        pool = sorted((q for q in queries if q["case"] == case and q["relevant"] and q["id"] not in used), key=lambda q: q["id"])
        out += [("multihop-rag", q) for q in random.Random(f"{AUDIT_SEED}{case}").sample(pool, n)]
    return out


def sample():
    """[(dataset, query)] deterministic; ids go to the output."""
    out = []
    for ds, case, n in QUOTA:
        docs, queries = datasets.load(ds, "validation", 13407 if ds == "miracl-fr" else None, False)
        pool = sorted((q for q in queries if case is None or q["case"] == case), key=lambda q: q["id"])
        if case == "null_query":
            pool = [q for q in pool if not q["relevant"]]
        else:
            pool = [q for q in pool if q["relevant"]]
        out += [(ds, q) for q in random.Random(f"{SEED}{ds}{case}").sample(pool, n)]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tier", choices=list(TIERS), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=["free", "strict", "cite"], default="free",
                   help="V2.4-a3: strict appends a fixed answer-format instruction to the question (lib/ unchanged)")
    p.add_argument("--only-multihop", action="store_true", help="V2.4-a3: skip MIRACL-FR questions")
    p.add_argument("--limit", type=int, help="smoke: first N questions of each dataset group")
    p.add_argument("--audit", action="store_true", help="V2.5: 100 unused answerable MultiHop questions for the citation audit")
    p.add_argument("--ids", help="V2.4-d: file with one question id per line (restricts the sample)")
    a = p.parse_args(argv)
    os.environ.update(RAH_LANG_WEIGHTS="fr=4", LLM_MODEL_QUICK="rag-quick", LLM_MODEL_DEFAULT="rag-default",
                      LLM_MODEL_DEEP="rag-deep", QUERY_MODE_ACTIVE=a.tier, LLM_TIMEOUT_DEFAULT="600")
    sys.path.insert(0, LIB_DIR)
    from generation import generate_answer, is_non_answer
    from llm_helper import llm_generate
    from .weighted import WeightedRrf
    from .resources import DATA_DIR, ResourceMonitor, container_pid

    qs = audit_sample() if a.audit else sample()
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        qs = [(ds, q) for ds, q in qs if q["id"] in keep]
    if a.only_multihop:
        qs = [(ds, q) for ds, q in qs if ds == "multihop-rag"]
    if a.limit:
        seen, keep = {}, []
        for ds, q in qs:
            k = (ds, q["case"] if ds == "multihop-rag" else None)
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= a.limit:
                keep.append((ds, q))
        qs = keep
    rows_path = a.out + "l"  # .json -> .jsonl, incremental (resumable)
    done = {json.loads(l)["id"]: json.loads(l) for l in open(rows_path)} if os.path.exists(rows_path) else {}
    env = {"FASTEMBED_MODEL": "intfloat/multilingual-e5-large", "EMBEDDING_DIMENSION": "1024",
           "RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}
    ret, corpus = {}, {}
    for ds in ("multihop-rag", "miracl-fr"):
        docs, _ = datasets.load(ds, "validation", 13407 if ds == "miracl-fr" else None, False)
        corpus[ds] = datasets.chunk_docs(docs)
        n = "miracl_fr_13407" if ds == "miracl-fr" else "multihop_rag_all"
        ret[ds] = WeightedRrf(f"rah_{n}_dense_multilingual_e5_large", 1.0, env=env)
    cold = None
    with ResourceMonitor(DATA_DIR, container_pid("rah-qdrant")) as mon:
        t = time.perf_counter()
        llm_generate("Say OK.", 5)  # loads the tier (llama-swap swap): cold cost, excluded from latency stats
        cold = time.perf_counter() - t
        ret["miracl-fr"].search("warm-up", 5); ret["multihop-rag"].search("warm-up", 5)
        with open(rows_path, "a", encoding="utf-8") as f:
            for ds, q in qs:
                if q["id"] in done:
                    continue
                t0 = time.perf_counter()
                ids = list(dict.fromkeys(ret[ds].search(q["text"], 20)))[:TOP_CHUNKS]
                t1 = time.perf_counter()
                chunks = [{"text": corpus[ds][c], "filename": datasets.doc_of(c), "source": datasets.doc_of(c)} for c in ids]
                ask = q["text"] + {"free": "", "strict": " " + STRICT, "cite": " " + CITE}[a.format]
                ans = generate_answer(ask, chunks, config={"citations": True, "num_predict": MAX_TOKENS,
                                                                  "answer_lang": "fr" if ds == "miracl-fr" else "en"})
                t2 = time.perf_counter()
                body = (ans or "").split("\n\nSources:")[0]
                cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", body)})
                valid = [n for n in cited if 1 <= n <= len(chunks)]
                rel = q["relevant"]
                row = {"id": q["id"], "dataset": ds, "case": q.get("case"), "failed": ans is None,
                       "retrieval_s": t1 - t0, "generation_s": t2 - t1, "total_s": t2 - t0,
                       "answer": ans, "gold": q.get("answer"), "abstained": is_non_answer(body) or "insufficient" in body.lower(),
                       "exact": exact(q["answer"], body) if ds == "multihop-rag" and rel else None,
                       "cited": cited, "valid_cited": valid, "context_docs": [c["source"] for c in chunks],
                       "cited_in_evidence": sum(1 for n in valid if chunks[n - 1]["source"] in rel) if rel else None}
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                done[q["id"]] = row
    rows = [done[q["id"]] for _, q in qs]
    pc = lambda v, x: round(percentile(v, x), 2) if v else None
    ok = [r for r in rows if not r["failed"]]
    ans_mh = [r for r in ok if r["exact"] is not None]
    null = [r for r in ok if r["case"] == "null_query"]
    cit = [r for r in ok if r["cited_in_evidence"] is not None]
    summary = {"tier": a.tier, "model": TIERS[a.tier], "questions": len(rows), "failed": len(rows) - len(ok), "cold_first_call_s": round(cold, 1),
               "total_s": {"p50": pc([r["total_s"] for r in ok], 50), "p95": pc([r["total_s"] for r in ok], 95)},
               "retrieval_s": {"p50": pc([r["retrieval_s"] for r in ok], 50), "p95": pc([r["retrieval_s"] for r in ok], 95)},
               "generation_s": {"p50": pc([r["generation_s"] for r in ok], 50), "p95": pc([r["generation_s"] for r in ok], 95)},
               "exact_rate": sum(r["exact"] for r in ans_mh) / len(ans_mh) if ans_mh else None,
               "false_refusal_rate": sum(r["abstained"] for r in ans_mh) / len(ans_mh) if ans_mh else None,
               "abstain_on_null_rate": sum(r["abstained"] for r in null) / len(null) if null else None,
               "answers_with_valid_citation": sum(bool(r["valid_cited"]) for r in ok) / len(ok) if ok else None,
               "citation_in_evidence_precision": sum(r["cited_in_evidence"] for r in cit) / max(1, sum(len(r["valid_cited"]) for r in cit)),
               "invalid_citation_markers": sum(len(r["cited"]) - len(r["valid_cited"]) for r in ok),
               "resources": mon.summary, "config": {"top_chunks": TOP_CHUNKS, "max_tokens": MAX_TOKENS, "seed": SEED, "retrieval": "V2.2 reference (e5+SPLADE, fr dense weight 4)",
                                                      "llm_timeout_s": 600, "ttft_measured": False, "format": a.format}}
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
