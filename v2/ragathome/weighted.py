"""V2.2 experiment: dense + SPLADE fused by client-side weighted RRF (qdrant-client 1.15.1 has no RRF weights).

Each route is queried separately (limit 2 x top_k, as lib/ prefetch) and fused with

weights (1, 1) reproduce the server-side Fusion.RRF ranking (control run, see journal).
"""
import os
from contextlib import nullcontext

from .oneroute import OneRoute

RRF_K = int(os.environ.get("RAH_RRF_K", "1"))
RANK0 = int(os.environ.get("RAH_RRF_RANK0", "1"))


class WeightedRrf(OneRoute):
    def __init__(self, collection, dense_weight, **kw):
        super().__init__(collection, "splade", **kw)
        self.dense_weight = float(dense_weight)
        self.config |= {"route": "dense+splade weighted RRF", "dense_weight": self.dense_weight,
                        "rrf_k": RRF_K, "rrf_rank0": RANK0}

    def search(self, query, k):
        from qdrant_client import models
        timer = self.timer
        with timer.stage("query_embed_dense") if timer else nullcontext():
            dense = self._search._get_dense_embedding(os.environ.get("RAH_QUERY_PREFIX", "") + query)
        with timer.stage("query_sparse_embed+qdrant_rrf") if timer else nullcontext():
            s = self._search._get_sparse_embedding(query)
            if not s:
                raise RuntimeError("SPLADE query embedding failed")
            c, lists = self._client(), []
            for q, using in ((dense, "dense"), (models.SparseVector(indices=s["indices"], values=s["values"]), "sparse")):
                lists.append(c.query_points(self.collection, query=q, using=using, limit=k * 2, with_payload=["source"]).points)
            score, src = {}, {}
            for w, pts in zip((self.dense_weight, 1.0), lists):
                for r, p in enumerate(pts):
                    score[p.id] = score.get(p.id, 0.0) + w / (RRF_K + RANK0 + r)
                    src[p.id] = p.payload["source"]
        return [src[i] for i, _ in sorted(score.items(), key=lambda t: -t[1])[:k]]
