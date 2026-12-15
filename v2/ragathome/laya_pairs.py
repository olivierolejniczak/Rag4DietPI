"""V2.4-i step 1 (main env): export (answer, citation) pairs with the carrying sentence and the cited chunk."""
import csv
import json
import os
import re
import sys

os.environ["RAH_LANG_WEIGHTS"] = "fr=4"
from . import datasets
from .answer import TOP_CHUNKS
from .citecheck import ENV, carrying
from .weighted import WeightedRrf


def run(gen_path, verdict_csv, out_path):
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    verd = {r["id"]: r["verdict"] for r in csv.DictReader(open(verdict_csv, encoding="utf-8"))}
    docs, qs = datasets.load("multihop-rag", "validation", None, False)
    corpus, text = datasets.chunk_docs(docs), {q["id"]: q["text"] for q in qs}
    ret = WeightedRrf("rah_multihop_rag_all_dense_multilingual_e5_large", 1.0, env=ENV)
    out = []
    for i, v in verd.items():
        g = gen[i]
        chunks = list(dict.fromkeys(ret.search(text[i], 20)))[:TOP_CHUNKS]
        assert [datasets.doc_of(c) for c in chunks] == g["context_docs"]
        body = re.sub(r"<think></think>\s*", "", g["answer"].split("\n\nSources:")[0])
        cits = [{"n": n, "claim": re.sub(r"\[[^\]]*\]", "", " ".join(carrying(body, n))).strip(), "passage": corpus[chunks[n - 1]]}
                for n in g["valid_cited"]]
        out.append({"id": i, "verdict_claude": v, "cits": cits})
    json.dump(out, open(out_path, "w"), ensure_ascii=False)
    print(len(out), "answers")


if __name__ == "__main__":
    run(*sys.argv[1:4])
