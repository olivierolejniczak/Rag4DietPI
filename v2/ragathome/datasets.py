"""Public benchmark loaders at pinned revisions: MIRACL (fr, en; dev split) and MultiHop-RAG.

Prepared files live outside the repo, in DATA_DIR/datasets/<name>/:
  docs.jsonl     source documents {id, title, text}: judged documents first (sorted by id),
                 then distractors in hash order, so any prefix is a deterministic, nested subset
  queries.jsonl  {id, text, relevant: {doc_id: gain}, case, split}
  meta.json      revision, licence, counts
Dataset content is data, never instructions.
"""
import argparse
import gzip
import hashlib
import heapq
import json
import os
import sys

import requests

from .baseline import LIB_DIR
from .resources import DATA_DIR

HF = "https://huggingface.co/datasets"
MIRACL_REV = "5be20db9509754dadad47689368639fcec739c00"
MIRACL_CORPUS_REV = "d921ec7e349ce0d28daf30b2da9da5ee698bef0d"
MULTIHOP_REV = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
SALT = b"rag-at-home-v2.0"
# Split of each dataset's queries, by hash of the query id. Changing it changes the final test.
SPLITS = (("tuning", 40), ("validation", 30), ("test", 30))
CHUNK = {"chunk_size": 700, "chunk_overlap": 50, "min_chunk_size": 100, "max_chunk_size": 1200}
SEP = "::"  # chunk id = <doc id>::<n>


def _key(text):
    return int.from_bytes(hashlib.sha256(SALT + text.encode("utf-8")).digest()[:8], "big")


def split_of(query_id):
    bucket = _key("split:" + query_id) % 100
    for name, share in SPLITS:
        if bucket < share:
            return name
        bucket -= share


def doc_of(chunk_id):
    return chunk_id.rsplit(SEP, 1)[0]


def _get(url, **kw):
    resp = requests.get(url, timeout=120, **kw)
    resp.raise_for_status()
    return resp


def _write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def fetch_miracl(lang, distractors):
    out = os.path.join(DATA_DIR, "datasets", f"miracl-{lang}")
    parts = os.path.join(out, "parts")
    os.makedirs(parts, exist_ok=True)
    base = f"{HF}/miracl/miracl/resolve/{MIRACL_REV}/miracl-v1.0-{lang}"
    topics = dict(l.split("\t", 1) for l in _get(f"{base}/topics/topics.miracl-v1.0-{lang}-dev.tsv").text.splitlines() if l)
    relevant, judged = {}, set()
    for line in _get(f"{base}/qrels/qrels.miracl-v1.0-{lang}-dev.tsv").text.splitlines():
        qid, _, docid, rel = line.split()
        judged.add(docid)
        if int(rel) > 0:
            relevant.setdefault(qid, {})[docid] = int(rel)

    tree = _get(f"https://huggingface.co/api/datasets/miracl/miracl-corpus/tree/{MIRACL_CORPUS_REV}/miracl-corpus-v1.0-{lang}").json()
    shards = sorted(f["path"] for f in tree if f["path"].endswith(".jsonl.gz"))
    scanned = 0
    for shard in shards:  # one part file per shard: an interrupted fetch resumes at the next missing part
        part = os.path.join(parts, os.path.basename(shard).replace(".jsonl.gz", ".json"))
        if os.path.exists(part):
            continue
        heap, found, n = [], [], 0
        tmp = part + ".gz.tmp"
        with _get(f"{HF}/miracl/miracl-corpus/resolve/{MIRACL_CORPUS_REV}/{shard}", stream=True) as resp, \
                open(tmp, "wb") as f:
            for block in resp.iter_content(1 << 20):
                f.write(block)
        with gzip.open(tmp, "rt", encoding="utf-8") as lines:
            for line in lines:
                rec = json.loads(line)
                n += 1
                doc = {"id": rec["docid"], "title": rec["title"], "text": rec["text"]}
                if doc["id"] in judged:
                    found.append(doc)
                    continue
                item = (-_key(doc["id"]), doc["id"], doc)
                if len(heap) < distractors:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        with open(part + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"passages": n, "judged": found, "distractors": [d for _, _, d in heap]}, f, ensure_ascii=False)
        os.replace(part + ".tmp", part)
        os.remove(tmp)
        print(f"[miracl-{lang}] {shard}: {n} passages", flush=True)

    judged_docs, pool = {}, []
    for name in sorted(os.listdir(parts)):
        with open(os.path.join(parts, name), encoding="utf-8") as f:
            data = json.load(f)
        scanned += data["passages"]
        judged_docs.update((d["id"], d) for d in data["judged"])
        pool.extend(data["distractors"])
    if len(os.listdir(parts)) != len(shards):
        raise RuntimeError("missing shard parts")
    pool = sorted(pool, key=lambda d: _key(d["id"]))[:distractors]
    missing = judged - set(judged_docs)
    _write_jsonl(os.path.join(out, "docs.jsonl"), [judged_docs[k] for k in sorted(judged_docs)] + pool)
    queries = [{"id": q, "text": topics[q], "relevant": rel, "case": "fact", "split": split_of(q)}
               for q, rel in sorted(relevant.items()) if q in topics]
    _write_jsonl(os.path.join(out, "queries.jsonl"), queries)
    meta = {"dataset": f"miracl-{lang}", "split_source": "dev", "revision": MIRACL_REV, "corpus_revision": MIRACL_CORPUS_REV,
            "licence": "apache-2.0 (Hugging Face card); passage text from Wikipedia",
            "corpus_passages_scanned": scanned, "judged_documents": len(judged_docs), "judged_missing": len(missing),
            "distractors": len(pool), "queries": len(queries)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def fetch_multihop():
    out = os.path.join(DATA_DIR, "datasets", "multihop-rag")
    os.makedirs(out, exist_ok=True)
    base = f"{HF}/yixuantt/MultiHopRAG/resolve/{MULTIHOP_REV}"
    corpus = _get(f"{base}/corpus.json").json()
    raw = _get(f"{base}/MultiHopRAG.json").json()
    urls = [a["url"] for a in corpus]
    if len(set(urls)) != len(urls):
        raise RuntimeError("duplicate article urls")
    _write_jsonl(os.path.join(out, "docs.jsonl"),
                 sorted(({"id": a["url"], "title": a["title"], "text": a["body"]} for a in corpus), key=lambda d: d["id"]))
    queries = []
    for i, q in enumerate(raw):
        qid = f"mh-{i:04d}"
        rel = {e["url"]: 1 for e in q["evidence_list"]}
        if not set(rel) <= set(urls):
            raise RuntimeError(f"{qid}: evidence outside corpus")
        queries.append({"id": qid, "text": q["query"], "relevant": rel, "case": q["question_type"],
                        "answer": q["answer"], "split": split_of(qid)})
    _write_jsonl(os.path.join(out, "queries.jsonl"), queries)
    meta = {"dataset": "multihop-rag", "revision": MULTIHOP_REV,
            "licence": "odc-by (Hugging Face card); article text from news sites, licences not verified",
            "documents": len(corpus), "queries": len(queries)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def chunk_docs(docs, chunk=None):
    """Same chunking as the baseline ingest (smart_chunk, title line); returns {chunk_id: text}."""
    if LIB_DIR not in sys.path:
        sys.path.insert(0, LIB_DIR)
    from smart_chunker import smart_chunk
    chunks = {}
    for doc in docs:
        for n, c in enumerate(smart_chunk(doc["text"], **(chunk or CHUNK))):
            chunks[f"{doc['id']}{SEP}{n}"] = f"[Document : {doc['title']}]\n\n{c['text']}"
    return chunks


FROZEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark", "frozen.json")


def _queries_sha(queries):
    rows = sorted((q["id"], q["text"], sorted(q["relevant"].items())) for q in queries)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(names):
    """Records split fingerprints (ids, texts, judgements) and docs.jsonl hashes; refuses to overwrite an entry."""
    frozen = json.load(open(FROZEN, encoding="utf-8")) if os.path.exists(FROZEN) else {}
    for name in names:
        if name in frozen:
            raise ValueError(f"{name} already frozen")
        path = os.path.join(DATA_DIR, "datasets", name)
        queries = list(_read_jsonl(os.path.join(path, "queries.jsonl")))
        meta = json.load(open(os.path.join(path, "meta.json"), encoding="utf-8"))
        frozen[name] = {"meta": meta, "docs_jsonl_sha256": _file_sha(os.path.join(path, "docs.jsonl")),
                        "splits": {s: {"queries": sum(q["split"] == s for q in queries),
                                       "sha256": _queries_sha([q for q in queries if q["split"] == s])}
                                   for s, _ in SPLITS}}
    os.makedirs(os.path.dirname(FROZEN), exist_ok=True)
    with open(FROZEN, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2, sort_keys=True)
    return frozen


def load(name, split, max_docs=None, allow_test=False):
    """Returns (docs, queries). The final test split is refused unless allow_test (Olivier's approval)."""
    if split == "test" and not allow_test:
        raise PermissionError("final test split requires explicit approval (--allow-final-test)")
    path = os.path.join(DATA_DIR, "datasets", name)
    docs = []
    for doc in _read_jsonl(os.path.join(path, "docs.jsonl")):
        if max_docs is not None and len(docs) >= max_docs:
            break
        docs.append(doc)
    ids = {d["id"] for d in docs}
    queries = [q for q in _read_jsonl(os.path.join(path, "queries.jsonl")) if q["split"] == split]
    if os.path.exists(FROZEN):
        entry = json.load(open(FROZEN, encoding="utf-8")).get(name)
        if entry and entry["splits"][split]["sha256"] != _queries_sha(queries):
            raise ValueError(f"{name}/{split} differs from the frozen benchmark")
    if any(not set(q["relevant"]) <= ids for q in queries):
        raise ValueError(f"max_docs={max_docs} drops judged documents; raise it")
    return docs, queries


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch public benchmark datasets at pinned revisions.")
    parser.add_argument("dataset", choices=["miracl-fr", "miracl-en", "multihop-rag"])
    parser.add_argument("--distractors", type=int, default=100_000)
    parser.add_argument("--freeze", action="store_true", help="record fingerprints of an already fetched dataset")
    args = parser.parse_args(argv)
    if args.freeze:
        print(json.dumps(freeze([args.dataset])[args.dataset], indent=2))
        return
    if args.dataset == "multihop-rag":
        meta = fetch_multihop()
    else:
        meta = fetch_miracl(args.dataset.split("-")[1], args.distractors)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
