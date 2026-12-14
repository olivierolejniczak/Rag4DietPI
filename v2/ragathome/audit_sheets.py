"""V2.5: audit sheets with the cited passage shown next to the sentence that cites it (no judgement).

Re-runs the frozen V2.2 retrieval for each audited question (deterministic) to recover the exact chunks given to the
LLM (the answer rows only keep their source URLs), checks the sources match, and highlights shared content words."""
import csv
import json
import os
import re
import sys

from . import datasets
from .answer import TOP_CHUNKS
from .weighted import WeightedRrf

STOP = set("the a an of to in on and or for with is are was were be by as at that this it its from has have had not "
           "does did which who what when where how their they than then also but about into over after before".split())


def words(t):
    return {w for w in re.findall(r"[a-z0-9]{3,}", t.lower()) if w not in STOP}


def highlight(text, keys, limit=1400):
    # show the most relevant window of the passage, keywords in **bold**
    low, best, bi = text.lower(), -1, 0
    for i in range(0, max(1, len(text) - 1), 200):
        s = sum(k in low[i:i + limit] for k in keys)
        if s > best:
            best, bi = s, i
    win = text[bi:bi + limit]
    win = re.sub(r"\b([A-Za-z0-9]{3,})\b", lambda m: f"**{m.group(1)}**" if m.group(1).lower() in keys else m.group(1), win)
    return ("… " if bi else "") + win.replace("\n", " ") + (" …" if bi + limit < len(text) else "")


def main(csv_in, gen_jsonl, md_out):
    os.environ["RAH_LANG_WEIGHTS"] = "fr=4"
    rows = list(csv.DictReader(open(csv_in, encoding="utf-8", newline="")))
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_jsonl, encoding="utf-8")}
    docs, _ = datasets.load("multihop-rag", "validation", None, False)
    corpus = datasets.chunk_docs(docs)
    env = {"FASTEMBED_MODEL": "intfloat/multilingual-e5-large", "EMBEDDING_DIMENSION": "1024",
           "RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}
    ret = WeightedRrf("rah_multihop_rag_all_dense_multilingual_e5_large", 1.0, env=env)
    out = ["# Audit des citations — fiches avec le passage cité (échantillon 2, 38 réponses citées)\n",
           "Pour chaque citation [n] : lis la phrase de la réponse qui la porte, puis le passage n (mots communs en **gras**). "
           "Écris **OK** si le passage soutient l'affirmation, **KO** s'il ne la soutient pas ou si la réponse invente, **ambigu** si tu ne peux pas trancher. "
           "Un verdict par réponse : OK seulement si **toutes** ses citations sont OK. **Non jugé par Claude** ; les mots en gras ne prouvent rien.\n"]
    mismatches = 0
    for r in rows:
        g = gen[r["id"]]
        text = next(q["text"] for q in datasets.load("multihop-rag", "validation", None, False)[1] if q["id"] == r["id"]) if False else r["question"]
        ids = list(dict.fromkeys(ret.search(text, 20)))[:TOP_CHUNKS]
        if [datasets.doc_of(c) for c in ids] != g["context_docs"]:
            mismatches += 1
        body = g["answer"].split("\n\nSources:")[0]
        sents = re.split(r"(?<=[.!?])\s+|\n+", body)
        out.append(f"\n---\n## {r['n']}. `{r['id']}` — {r['type']}\n**Question :** {text}\n\n**Réponse :** {body}\n")
        for n in g["valid_cited"]:
            carrying = " ".join(s for s in sents if re.search(rf"\[[^\]]*\b{n}\b[^\]]*\]", s)) or body
            keys = words(carrying) & words(corpus[ids[n - 1]])
            out.append(f"\n**Citation [{n}]** — source : {datasets.doc_of(ids[n - 1])}\n"
                       f"- Phrase qui cite : « {carrying.strip()} »\n- Passage [{n}] : {highlight(corpus[ids[n - 1]], keys)}\n")
        out.append("\n**Verdict (OK / KO / ambigu) :** ____  **Note :** ____\n")
    open(md_out, "w", encoding="utf-8").write("".join(out))
    print(json.dumps({"sheets": len(rows), "retrieval_mismatches": mismatches}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
