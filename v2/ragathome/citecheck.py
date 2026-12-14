"""V2.4-e: post-generation citation filter by dense similarity (no LLM). Keeps [n] if max over the sentences that
carry it of cos(e5 query(sentence), e5 passage(chunk n)) >= threshold. Threshold fixed a priori (no judgement used):
25th percentile of that score over all (answer, cited chunk) pairs of the audited cited answers."""
import json
import math
import os
import re
import sys

os.environ["RAH_LANG_WEIGHTS"] = "fr=4"
from . import datasets
from .answer import TOP_CHUNKS
from .weighted import WeightedRrf

ENV = {"FASTEMBED_MODEL": "intfloat/multilingual-e5-large", "EMBEDDING_DIMENSION": "1024",
       "RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def sentences(body):
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
    return [s for s in parts if re.sub(r"[\[\],\s\d]", "", s)]  # drop bracket-only fragments


def carrying(body, n):
    ss = sentences(body)
    own = [s for s in ss if re.search(rf"\[[^\]]*\b{n}\b[^\]]*\]", s)]
    return own or ss  # grouped citation at the end: attach to every sentence


def run(gen_path, ids_path, out_path):
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    ids = [l.strip() for l in open(ids_path) if l.strip()]
    docs, qs = datasets.load("multihop-rag", "validation", None, False)
    corpus, text = datasets.chunk_docs(docs), {q["id"]: q["text"] for q in qs}
    ret = WeightedRrf("rah_multihop_rag_all_dense_multilingual_e5_large", 1.0, env=ENV)
    rows = []
    for i in ids:
        g = gen[i]
        chunks = list(dict.fromkeys(ret.search(text[i], 20)))[:TOP_CHUNKS]
        assert [datasets.doc_of(c) for c in chunks] == g["context_docs"]
        body = g["answer"].split("\n\nSources:")[0]
        for n in g["valid_cited"]:
            sents = carrying(body, n)
            p = ret._dense.get_embeddings_batch(["passage: " + corpus[chunks[n - 1]]])[0]
            best = max(((cos(ret._search._get_dense_embedding("query: " + s), p), s) for s in sents), key=lambda t: t[0])
            rows.append({"id": i, "n": n, "score": best[0], "sentence": best[1], "passage": corpus[chunks[n - 1]][:700]})
    sc = sorted(r["score"] for r in rows)
    thr = sc[int(0.25 * len(sc))]
    for r in rows:
        r["kept"] = r["score"] >= thr
    json.dump({"threshold": thr, "rule": "25th percentile of all cited-pair scores, fixed a priori", "pairs": rows},
              open(out_path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"pairs": len(rows), "threshold": round(thr, 4), "kept": sum(r["kept"] for r in rows)}))


if __name__ == "__main__":
    run(*sys.argv[1:4])
