"""V2.2 experiment: cross-encoder reranking of the top-N of the reference fusion (e5 dense + SPLADE, native RRF).

Only the order of the first N results changes (ranks N+1.. keep the fusion order), so Recall@50 is unchanged
by construction. Candidate texts come from the payload ("text", the same text that was embedded).
"""
import os
from contextlib import nullcontext

from .baseline import QdrantBaseline

MODEL = "jinaai/jina-reranker-v2-base-multilingual"


class Reranked(QdrantBaseline):
    def __init__(self, collection, top_n=20, model=MODEL, **kw):
        super().__init__(collection, **kw)
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self._ce = TextCrossEncoder(model, cache_dir=os.environ["FASTEMBED_CACHE_DIR"])
        self.top_n = top_n
        self.config |= {"reranker": model, "rerank_top_n": top_n}

    def reset(self):
        raise RuntimeError("reranking queries an existing collection; use --reuse-index")

    def upsert_many(self, items, timer=None):
        if items:
            raise RuntimeError(f"{len(items)} passages missing from {self.collection}")

    def search(self, query, k):
        timer = self.timer
        with timer.stage("query_embed_dense") if timer else nullcontext():
            dense = self._search._get_dense_embedding(os.environ.get("RAH_QUERY_PREFIX", "") + query)
        with timer.stage("query_sparse_embed+qdrant_rrf") if timer else nullcontext():
            hits = self._search._hybrid_search_client(query, top_k=k, hyde_embedding=dense, collection=self.collection)
        if hits is None:
            raise RuntimeError("native hybrid search failed")
        head, tail = hits[:self.top_n], hits[self.top_n:]
        with timer.stage("rerank") if timer else nullcontext():
            scores = list(self._ce.rerank(query, [h["text"] for h in head]))
        order = sorted(range(len(head)), key=lambda i: -scores[i])
        return [head[i]["source"] for i in order] + [h["source"] for h in tail]
