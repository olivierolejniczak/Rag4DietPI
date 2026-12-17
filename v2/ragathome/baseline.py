"""Adapter for the current Rag4DietPI retrieval path: dense (FastEmbed) + SPLADE, Qdrant native RRF.

Calls the unmodified lib/ helpers. Only the endpoint and collection are redirected to the
separate V2 Qdrant (127.0.0.1:6433, collections prefixed rah_). The silent fallbacks of
lib/hybrid_search.hybrid_search (HTTP, legacy, dense-only) are bypassed on purpose: a
benchmark must fail loudly rather than measure a degraded path.
"""
from contextlib import nullcontext
import hashlib
import os
import sys
import uuid

# Profile chosen by setup-rag-core.sh on this machine (15 GiB RAM): bge-base, 768 dims.
BASELINE_ENV = {
    "QDRANT_HOST": "http://127.0.0.1:6433",
    "QDRANT_GRPC_PORT": "6434",
    "QDRANT_CLIENT_ENABLED": "true",
    "DENSE_VECTOR_NAME": "dense",
    "SPARSE_VECTOR_NAME": "sparse",
    "SPARSE_EMBED_ENABLED": "true",
    "SPARSE_EMBED_MODEL": "prithivida/Splade_PP_en_v1",
    "HYBRID_SEARCH_MODE": "native",
    "FASTEMBED_MODEL": "BAAI/bge-base-en-v1.5",
    "EMBEDDING_DIMENSION": "768",
}
REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LIB_DIR = os.path.join(REPO_DIR, "lib")
# Models live outside the repo, next to the V2 Qdrant volume.
DEFAULT_CACHE = os.path.join(os.path.dirname(REPO_DIR), "rag-at-home-data", "cache", "fastembed")
_NS = uuid.UUID("5b0c1f6e-7d1a-4c64-9b5e-2f6a1d3c8e90")


def point_id(doc_id):
    return str(uuid.uuid5(_NS, doc_id))


def check_reuse(corpus, have, stored_hashes):
    """Resume check: return (pending_ids, mismatched_ids) for a reused index.

    An indexed point is reused only when its payload text hash equals the
    current corpus text. Missing points are pending; stale points are reported
    separately so the caller can refuse to benchmark on a changed corpus.
    """
    pending, mismatched = [], []
    for doc_id, text in corpus.items():
        pid = point_id(doc_id)
        if pid not in have:
            pending.append(doc_id)
            continue
        expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if stored_hashes.get(pid) != expected:
            mismatched.append(doc_id)
    return pending, mismatched


def versions(qdrant_host, cache_dir):
    """Server, package and model-snapshot versions, recorded in the manifest."""
    import glob
    import importlib.metadata as md
    import requests
    pkgs = {}
    for name in ("qdrant-client", "fastembed", "onnxruntime"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    snapshots = sorted(p.split("models--", 1)[1] for p in glob.glob(os.path.join(cache_dir, "models--*", "snapshots", "*")))
    return {"qdrant_server": requests.get(qdrant_host, timeout=5).json().get("version"),
            "packages": pkgs, "model_snapshots": snapshots}


class QdrantBaseline:
    def __init__(self, collection, batch_size=64, cache_dir=None, env=None, sparse_from=None):
        if not collection.startswith("rah_"):
            raise ValueError("V2 collections must be prefixed rah_")
        os.environ.update(BASELINE_ENV, **(env or {}))
        if os.environ["QDRANT_HOST"].endswith(":6333"):
            raise ValueError("refusing to use the production Qdrant port 6333")
        os.environ["FASTEMBED_CACHE_DIR"] = cache_dir or os.environ.get("FASTEMBED_CACHE_DIR") or DEFAULT_CACHE
        if LIB_DIR not in sys.path:
            sys.path.insert(0, LIB_DIR)
        import embedding_helper, sparse_embedding_helper, hybrid_search, qdrant_hybrid_helper
        self._dense, self._sparse = embedding_helper, sparse_embedding_helper
        self._search, self._qh = hybrid_search, qdrant_hybrid_helper
        self.collection, self.batch_size = collection, batch_size
        # V2.1 experiment flag: copy SPLADE passage vectors from the reference collection (same model,
        # same text, so same vectors) instead of recomputing them; only the dense model is re-embedded.
        self.sparse_from = sparse_from
        self.config = {k: os.environ[k] for k in BASELINE_ENV} | {"collection": collection,
                       "embed_batch": os.environ.get("RAH_EMBED_BATCH", "lib default (32)"),
                       "sparse_vectors_from": sparse_from,
                       "dense_prefixes": [os.environ.get("RAH_QUERY_PREFIX", ""), os.environ.get("RAH_PASSAGE_PREFIX", "")]}
        # lib/ silently degrades to dense-only when the query sparse embedding fails: check once up front.
        if not hybrid_search._get_sparse_embedding("probe") or not hybrid_search._get_dense_embedding("probe"):
            raise RuntimeError("SPLADE or dense query embedding unavailable")
        self.config["versions"] = versions(os.environ["QDRANT_HOST"], os.environ["FASTEMBED_CACHE_DIR"])

    def reset(self):
        self._qh.delete_collection(self.collection)
        if not self._qh.ensure_hybrid_collection(self.collection):
            raise RuntimeError(f"cannot create collection {self.collection}")
        from qdrant_client import models
        self._client().create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)

    def _client(self):
        from qdrant_client_helper import get_client
        client, _ = get_client()
        if client is None:
            raise RuntimeError("qdrant client unavailable")
        return client

    def count(self):
        try:
            return self._client().count(self.collection, exact=True).count
        except Exception:
            return 0

    @staticmethod
    def _error_is_missing_collection(error):
        if getattr(error, "status_code", None) == 404:
            return True
        text = str(error).lower()
        return "not found" in text or "doesn't exist" in text or "does not exist" in text

    def _collection_exists(self):
        try:
            self._client().get_collection(self.collection)
            return True
        except Exception as e:
            if self._error_is_missing_collection(e):
                return False
            raise

    def existing_ids(self):
        """Point ids already in the collection (empty only when it is absent).

        Errors while listing a non-empty collection are raised: returning an
        empty set would make the harness reset (delete) a valid collection.
        """
        ids, offset = set(), None
        try:
            while True:
                points, offset = self._client().scroll(self.collection, limit=10_000, offset=offset,
                                                       with_payload=False, with_vectors=False)
                ids.update(str(p.id) for p in points)
                if offset is None:
                    return ids
        except Exception as e:
            if self._error_is_missing_collection(e):
                return set()
            try:
                if not self._collection_exists():
                    return set()
            except Exception:
                pass
            raise RuntimeError(f"cannot list indexed points in {self.collection}: {e}") from e

    def existing_text_hashes(self):
        """{point_id: sha256(payload text)} for the resume hash check."""
        hashes, offset = {}, None
        try:
            while True:
                points, offset = self._client().scroll(self.collection, limit=10_000, offset=offset,
                                                       with_payload=["text"], with_vectors=False)
                for p in points:
                    text = (p.payload or {}).get("text")
                    if isinstance(text, str):
                        hashes[str(p.id)] = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if offset is None:
                    return hashes
        except Exception as e:
            raise RuntimeError(f"cannot read indexed passage text in {self.collection}: {e}") from e

    def embed(self, texts):
        # lib/ default embedding batch (32), as ingest_main uses it; batch_size only groups uploads.
        # SPLADE memory grows with batch x tokens x vocabulary: 64 reached 12.6 GB RSS and was OOM-killed.
        # RAH_EMBED_BATCH lowers the peak (onnxruntime arena) when RAM is short; vectors are unchanged.
        kw = self._batch_kw()
        dense = self._dense.get_embeddings_batch(self._passages(texts), **kw)
        sparse = self._sparse.get_sparse_embeddings_batch(texts, **kw)
        if any(s is None for s in sparse):
            raise RuntimeError("sparse embedding failed")
        return dense, sparse

    @staticmethod
    def _passages(texts):
        prefix = os.environ.get("RAH_PASSAGE_PREFIX", "")
        return [prefix + t for t in texts] if prefix else texts

    def _batch_kw(self):
        return {"batch_size": int(os.environ["RAH_EMBED_BATCH"])} if os.environ.get("RAH_EMBED_BATCH") else {}

    def copied_sparse(self, batch):
        """SPLADE vectors of the reference collection for unchanged passages; recomputed otherwise."""
        name = os.environ["SPARSE_VECTOR_NAME"]
        ids = [point_id(d) for d, _ in batch]
        got = {str(p.id): p for p in self._client().retrieve(self.sparse_from, ids, with_payload=["text"],
                                                              with_vectors=[name])}
        out = []
        for i, (_, text) in zip(ids, batch):
            p = got.get(i)
            if p is not None and p.payload.get("text") == text:
                out.append({"indices": list(p.vector[name].indices), "values": list(p.vector[name].values)})
            else:
                out.append(self._sparse.get_sparse_embeddings_batch([text], **self._batch_kw())[0])
                if out[-1] is None:
                    raise RuntimeError("sparse embedding failed")
        return out

    def upsert_many(self, items, timer=None):
        """items: list of (doc_id, text). Times embed and upsert separately when a timer is given."""
        from contextlib import nullcontext
        stage = timer.stage if timer else (lambda name: nullcontext())
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            texts = [t for _, t in batch]
            if self.sparse_from:
                with stage("embed"):
                    dense = self._dense.get_embeddings_batch(self._passages(texts), **self._batch_kw())
                with stage("sparse_copy"):
                    sparse = self.copied_sparse(batch)
            else:
                with stage("embed"):
                    dense, sparse = self.embed(texts)
            points = [{"id": point_id(d), "dense_vector": dv, "sparse_vector": sv,
                       "payload": {"doc_id": d, "source": d, "text": t}}
                      for (d, t), dv, sv in zip(batch, dense, sparse)]
            with stage("upsert"):
                if not self._qh.upload_hybrid_points(self.collection, points, self.batch_size):
                    raise RuntimeError("point upload failed")

    def upsert(self, doc_id, text):
        self.upsert_many([(doc_id, text)])

    def delete(self, doc_id):
        from qdrant_client import models
        self._client().delete(self.collection, wait=True, points_selector=models.FilterSelector(
            filter=models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))

    timer = None  # set by the harness to split query-side stages

    def search(self, query, k):
        # Dense query vector computed here only to time it apart; lib/ uses it as is (same vector, same path).
        timer = self.timer
        with timer.stage("query_embed_dense") if timer else nullcontext():
            # Prefix only the dense query vector (e5 models); SPLADE still sees the raw query.
            dense = self._search._get_dense_embedding(os.environ.get("RAH_QUERY_PREFIX", "") + query)
        with timer.stage("query_sparse_embed+qdrant_rrf") if timer else nullcontext():
            results = self._search._hybrid_search_client(query, top_k=k, hyde_embedding=dense, collection=self.collection)
        if results is None:
            raise RuntimeError("native hybrid search failed")
        return [r["source"] for r in results]
