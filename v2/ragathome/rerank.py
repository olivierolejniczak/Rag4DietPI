"""V2.2 experiment: cross-encoder reranking of the top-N of the reference fusion (e5 dense + SPLADE, native RRF).

Only the order of the first N results changes (ranks N+1.. keep the fusion order), so Recall@50 is unchanged
by construction. Candidate texts come from the payload ("text", the same text that was embedded).
"""
import os
from contextlib import nullcontext

from .baseline import QdrantBaseline

MODEL = "jinaai/jina-reranker-v2-base-multilingual"
MMARCO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
BGE_M3 = "onnx-community/bge-reranker-v2-m3-ONNX"


class Reranked(QdrantBaseline):
    def __init__(self, collection, top_n=20, model=None, **kw):
        super().__init__(collection, **kw)
        from fastembed.common.model_description import ModelSource
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        model = model or os.environ.get("RAH_RERANK_MODEL", MODEL)
        if model == MMARCO:  # not in FastEmbed's catalogue: register the official ONNX (Apache-2.0)
            TextCrossEncoder.add_custom_model(model, ModelSource(hf=model), model_file="onnx/model.onnx",
                                              license="apache-2.0", size_in_gb=0.47)
        if model == BGE_M3:  # BAAI/bge-reranker-v2-m3 (MIT), public ONNX int8 export, not in FastEmbed's catalogue
            TextCrossEncoder.add_custom_model(model, ModelSource(hf=model), model_file="onnx/model_int8.onnx",
                                              license="mit", size_in_gb=0.57)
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
