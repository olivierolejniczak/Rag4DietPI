"""V2.1 CDC experiment: dense + BM25 (Qdrant/bm25 via FastEmbed, IDF applied by Qdrant) fused by native RRF.

Only the sparse side differs from the baseline: same dense vectors (copied from the e5 collection, never
re-embedded), same prefetch limits (2 x top_k) and RRF as lib/hybrid_search._hybrid_search_client.
BM25 language follows the dataset (stemmer + stop words): french for miracl-fr, english otherwise.
"""
import os
from contextlib import nullcontext

from .baseline import QdrantBaseline

BM25_MODEL = "Qdrant/bm25"
# fastembed defaults, recorded in the manifest: k=1.2, b=0.75, avg_len=256 tokens (not tuned).


class Bm25Baseline(QdrantBaseline):
    def __init__(self, collection, source, language, **kw):
        super().__init__(collection, sparse_from=None, **kw)
        from fastembed import SparseTextEmbedding
        self._bm25 = SparseTextEmbedding(BM25_MODEL, cache_dir=os.environ["FASTEMBED_CACHE_DIR"], language=language)
        self.source, self.language = source, language
        self.config |= {"sparse": f"{BM25_MODEL} language={language} k=1.2 b=0.75 avg_len=256 (fastembed defaults)",
                        "dense_vectors_from": source}
        if not self._client().collection_exists(collection):
            self.build()

    def reset(self):
        raise RuntimeError("bm25 collections are built from the dense collection; use --reuse-index")

    def build(self, batch=256):
        from qdrant_client import models
        c = self._client()
        dense = c.get_collection(self.source).config.params.vectors["dense"]
        c.create_collection(self.collection, vectors_config={"dense": dense},
                            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                            on_disk_payload=True)
        from qdrant_client.models import PayloadSchemaType
        c.create_payload_index(self.collection, "doc_id", PayloadSchemaType.KEYWORD)
        offset = None
        while True:
            points, offset = c.scroll(self.source, limit=batch, offset=offset, with_payload=True, with_vectors=["dense"])
            if points:
                sparse = list(self._bm25.embed([p.payload["text"] for p in points]))
                c.upsert(self.collection, [models.PointStruct(
                    id=p.id, payload=p.payload,
                    vector={"dense": p.vector["dense"],
                            "sparse": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())})
                    for p, s in zip(points, sparse)], wait=True)
            if offset is None:
                return

    def upsert_many(self, items, timer=None):
        """Passages absent from the collection (resume, lifecycle check): dense + BM25 computed here."""
        from qdrant_client import models
        from .baseline import point_id
        stage = timer.stage if timer else (lambda name: nullcontext())
        for i in range(0, len(items), self.batch_size):
            batch = items[i:i + self.batch_size]
            texts = [t for _, t in batch]
            with stage("embed"):
                dense = self._dense.get_embeddings_batch(self._passages(texts), **self._batch_kw())
                sparse = list(self._bm25.embed(texts))
            with stage("upsert"):
                self._client().upsert(self.collection, [models.PointStruct(
                    id=point_id(d), payload={"doc_id": d, "source": d, "text": t},
                    vector={"dense": dv, "sparse": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())})
                    for (d, t), dv, s in zip(batch, dense, sparse)], wait=True)

    def search(self, query, k):
        from qdrant_client import models
        timer = self.timer
        with timer.stage("query_embed_dense") if timer else nullcontext():
            dense = self._search._get_dense_embedding(os.environ.get("RAH_QUERY_PREFIX", "") + query)
        with timer.stage("query_sparse_embed+qdrant_rrf") if timer else nullcontext():
            q = next(iter(self._bm25.query_embed(query)))
            res = self._client().query_points(
                self.collection, limit=k, with_payload=["source"], query=models.FusionQuery(fusion=models.Fusion.RRF),
                prefetch=[models.Prefetch(query=dense, using="dense", limit=k * 2),
                          models.Prefetch(query=models.SparseVector(indices=q.indices.tolist(), values=q.values.tolist()),
                                          using="sparse", limit=k * 2)])
        return [p.payload["source"] for p in res.points]
