"""V2.2 ablation (CDC): query a single route of an existing hybrid collection (no reindexing).

route = dense | splade | bm25. dense and splade read the e5 collection (dense + SPLADE vectors);
bm25 reads its "_bm25" sibling (dense + BM25 vectors). Same top_k, same payload, no fusion.
"""
import os
from contextlib import nullcontext

from .baseline import QdrantBaseline


class OneRoute(QdrantBaseline):
    def __init__(self, collection, route, language="english", **kw):
        super().__init__(collection, **kw)
        self.route = route
        self.config |= {"route": route}
        if route == "bm25":
            from fastembed import SparseTextEmbedding
            self._bm25 = SparseTextEmbedding("Qdrant/bm25", cache_dir=os.environ["FASTEMBED_CACHE_DIR"], language=language)
            self.config |= {"bm25_language": language}

    def reset(self):
        raise RuntimeError("one-route variants query an existing collection; use --reuse-index")

    def upsert_many(self, items, timer=None):
        if items:
            raise RuntimeError(f"{len(items)} passages missing from {self.collection}")

    def search(self, query, k):
        from qdrant_client import models
        timer = self.timer
        with timer.stage("query_embed_dense" if self.route == "dense" else "query_sparse_embed") if timer else nullcontext():
            if self.route == "dense":
                q, using = self._search._get_dense_embedding(os.environ.get("RAH_QUERY_PREFIX", "") + query), "dense"
            else:
                if self.route == "splade":
                    s = self._search._get_sparse_embedding(query)
                    if not s:
                        raise RuntimeError("SPLADE query embedding failed")
                    idx, val = s["indices"], s["values"]
                else:
                    e = next(iter(self._bm25.query_embed(query)))
                    idx, val = e.indices.tolist(), e.values.tolist()
                q, using = models.SparseVector(indices=idx, values=val), "sparse"
        with timer.stage("query_qdrant") if timer else nullcontext():
            res = self._client().query_points(self.collection, query=q, using=using, limit=k, with_payload=["source"])
        return [p.payload["source"] for p in res.points]
