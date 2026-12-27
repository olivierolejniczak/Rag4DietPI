"""Native Qdrant hybrid search with dense + sparse vectors

Feature: SPARSE_EMBED_ENABLED
Introduced: hybrid
Lifecycle: ACTIVE

Uses Qdrant's native prefetch + FusionQuery(RRF) for hybrid search.
Falls back to legacy Python RRF when sparse vectors unavailable.
"""
import os
import sys
import re
import unicodedata
import requests

# Ensure lib directory is in path for relative imports
_lib_dir = os.path.dirname(os.path.abspath(__file__))
if _lib_dir not in sys.path:
    sys.path.insert(0, _lib_dir)

def _get_hybrid_config():
    """Get hybrid search configuration"""
    return {
        "host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "collection": os.environ.get("COLLECTION_NAME", "documents"),
        "dense_name": os.environ.get("DENSE_VECTOR_NAME", "dense"),
        "sparse_name": os.environ.get("SPARSE_VECTOR_NAME", "sparse"),
        "sparse_enabled": os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true",
        "hybrid_mode": os.environ.get("HYBRID_SEARCH_MODE", "native"),
        "rrf_k": int(os.environ.get("HYBRID_RRF_K", "60")),
    }

def _get_dense_embedding(text):
    """Get dense embedding using FastEmbed"""
    try:
        from embedding_helper import get_embedding, is_fastembed_available
        if is_fastembed_available():
            return get_embedding(text[:8000])
    except ImportError:
        pass
    
    # Fallback to llama-swap (/v1/embeddings), same vector space as FASTEMBED_MODEL.
    try:
        _api = os.environ.get("LLM_API_BASE", "http://127.0.0.1:11434/v1").rstrip("/")
        _text = text[:2000]
        _q = os.environ.get("RAH_QUERY_PREFIX", "")
        if _q and not _text.startswith(_q):
            _text = _q + _text
        resp = requests.post(
            f"{_api}/embeddings",
            json={
                "model": os.environ.get("LLM_EMBED_MODEL", "rag-embed"),
                "input": _text
            },
            timeout=int(os.environ.get("EMBEDDING_TIMEOUT", "60"))
        )
        if resp.status_code == 200:
            _d = resp.json().get("data", [])
            if _d:
                vector = _d[0].get("embedding", [])
                expected_dim = int(os.environ.get("EMBEDDING_DIMENSION", "0") or 0)
                if expected_dim and vector and len(vector) != expected_dim:
                    if os.environ.get("DEBUG", "false").lower() == "true":
                        print(f"  [HYBRID] Fallback embedding dimension {len(vector)} != {expected_dim}, ignored")
                    return []
                return vector
    except Exception:
        pass
    return []

def _get_sparse_embedding(text):
    """Get sparse embedding using FastEmbed SparseTextEmbedding"""
    try:
        from sparse_embedding_helper import get_sparse_embedding, is_sparse_embed_available
        if is_sparse_embed_available():
            return get_sparse_embedding(text[:8000])
    except ImportError:
        pass
    return None

def _is_client_available():
    """Check if QdrantClient is available"""
    try:
        from qdrant_client import QdrantClient
        return True
    except ImportError:
        return False

def _lang_dense_weight(query):
    """V2.2-c (opt-in): dense weight for the query language from RAH_LANG_WEIGHTS (e.g. "fr=4"); None = feature off."""
    spec = os.environ.get("RAH_LANG_WEIGHTS", "")
    if not spec:
        return None
    weights = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(",") if kv)}
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        lang = detect(query)
    except Exception:
        return None
    return weights.get(lang)

def _weighted_rrf(client, models, collection_name, config, dense_vector, sparse_vector, top_k, w_dense):
    """Weighted RRF of the dense and sparse routes (k=1, ranks from 1, as in the V2 harness)."""
    from types import SimpleNamespace
    routes = (
        (dense_vector, config["dense_name"], w_dense),
        (models.SparseVector(indices=sparse_vector["indices"], values=sparse_vector["values"]), config["sparse_name"], 1.0),
    )
    score, pts = {}, {}
    for q, using, w in routes:
        res = client.query_points(collection_name=collection_name, query=q, using=using, limit=top_k * 2, with_payload=True).points
        for r, p in enumerate(res):
            score[p.id] = score.get(p.id, 0.0) + w / (2 + r)
            pts[p.id] = p
    best = sorted(score.items(), key=lambda t: -t[1])[:top_k]
    return SimpleNamespace(points=[SimpleNamespace(id=i, score=sc, payload=pts[i].payload) for i, sc in best])

def _int_env(key, default):
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _hybrid_search_client(query, top_k=5, hyde_embedding=None, collection=None, dense_vector=None, sparse_vector=None):
    """Native Qdrant hybrid search using QdrantClient with prefetch + RRF"""
    config = _get_hybrid_config()
    collection_name = collection or config["collection"]
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    
    try:
        from qdrant_client import QdrantClient, models
        
        # Get embeddings (precomputed vectors are reused across fan-out calls)
        if dense_vector is None:
            if hyde_embedding is not None:
                dense_vector = hyde_embedding
            else:
                dense_vector = _get_dense_embedding(query)
        
        if not dense_vector:
            if debug:
                print("  [HYBRID] No dense embedding generated")
            return []
        
        if sparse_vector is None:
            sparse_vector = _get_sparse_embedding(query)
        
        # Reuse the pooled gRPC client instead of opening a new channel on every
        # query -- multipass fires several searches per request.
        from qdrant_client_helper import get_client
        client, _mode = get_client()
        if client is None:
            # Pool disabled/unavailable -- fall back to a direct connection.
            host = config["host"].replace("http://", "").replace("https://", "")
            if ":" in host:
                host = host.split(":")[0]
            client = QdrantClient(
                host=host,
                grpc_port=int(os.environ.get("QDRANT_GRPC_PORT", "6334")),
                prefer_grpc=True,
                timeout=30,
            )

        # Build prefetch queries
        prefetch = [
            models.Prefetch(
                query=dense_vector,
                using=config["dense_name"],
                limit=top_k * 2,
            ),
        ]
        
        if sparse_vector:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector["indices"],
                        values=sparse_vector["values"],
                    ),
                    using=config["sparse_name"],
                    limit=top_k * 2,
                )
            )
            if debug:
                print(f"  [HYBRID] Using native RRF with dense + sparse")
        else:
            if debug:
                print(f"  [HYBRID] Sparse unavailable, dense-only search")
        
        # Execute hybrid query with RRF fusion
        lang_w = _lang_dense_weight(query) if sparse_vector else None
        if lang_w is not None:
            # RAH_LANG_WEIGHTS (V2.2-c, opt-in): client-side weighted RRF, one query per route
            results = _weighted_rrf(client, models, collection_name, config, dense_vector, sparse_vector, top_k, lang_w)
        else:
            results = client.query_points(
                collection_name=collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

        # Format results
        formatted = []
        for point in results.points:
            payload = point.payload or {}
            text = payload.get("text", "")
            if text:
                formatted.append({
                    "id": point.id,
                    "rrf_score": point.score,
                    "text": text,
                    "source": payload.get("source", ""),
                    "filepath": payload.get("filepath", ""),
                    "chunk_index": payload.get("chunk_index"),
                    "collection": collection_name,
                    "filename": payload.get("filename", "unknown"),
                    "section": payload.get("section", ""),
                    "chunk_type": payload.get("chunk_type", "chunk"),
                    "page_number": payload.get("page_number"),
                    "parser": payload.get("parser", "unknown"),
                    "sparse_model": payload.get("sparse_model", ""),
                    "parent_id": payload.get("parent_id"),
                    "parent_text": payload.get("parent_text"),
                    "section_path": payload.get("section_path"),
                    "content_hash": payload.get("content_hash", ""),
                    "parser_version": payload.get("parser_version", ""),
                    "chunker_version": payload.get("chunker_version", ""),
                    "embedding_model": payload.get("embedding_model", ""),
                    "paths": payload.get("paths", []),
                })
        
        if debug:
            print(f"  [HYBRID] Got {len(formatted)} results from native RRF")
        
        return formatted
        
    except Exception as e:
        if debug:
            print(f"  [HYBRID] Client error: {e}")
        return None

def _hybrid_search_http(query, top_k=5, hyde_embedding=None, collection=None, dense_vector=None, sparse_vector=None):
    """Native Qdrant hybrid search using HTTP API with prefetch + RRF"""
    config = _get_hybrid_config()
    collection_name = collection or config["collection"]
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    
    # Get embeddings (precomputed vectors are reused across fan-out calls)
    if dense_vector is None:
        if hyde_embedding is not None:
            dense_vector = hyde_embedding
        else:
            dense_vector = _get_dense_embedding(query)
    
    if not dense_vector:
        if debug:
            print("  [HYBRID] No dense embedding generated")
        return []
    
    if sparse_vector is None:
        sparse_vector = _get_sparse_embedding(query)
    
    # Build prefetch queries
    prefetch = [
        {
            "query": dense_vector,
            "using": config["dense_name"],
            "limit": top_k * 2,
        },
    ]
    
    if sparse_vector:
        prefetch.append({
            "query": {
                "indices": sparse_vector["indices"],
                "values": sparse_vector["values"],
            },
            "using": config["sparse_name"],
            "limit": top_k * 2,
        })
        if debug:
            print(f"  [HYBRID] Using native HTTP RRF with dense + sparse")
    else:
        if debug:
            print(f"  [HYBRID] Sparse unavailable, dense-only search")
    
    try:
        url = f"{config['host']}/collections/{collection_name}/points/query"
        resp = requests.post(
            url,
            json={
                "prefetch": prefetch,
                "query": {"fusion": "rrf"},
                "limit": top_k,
                "with_payload": True,
            },
            timeout=30,
        )
        
        if resp.status_code != 200:
            if debug:
                print(f"  [HYBRID] HTTP error: {resp.status_code}")
            return None
        
        data = resp.json()
        points = data.get("result", {}).get("points", [])
        
        # Format results
        formatted = []
        for point in points:
            payload = point.get("payload", {})
            text = payload.get("text", "")
            if text:
                formatted.append({
                    "id": point.get("id"),
                    "rrf_score": point.get("score", 0),
                    "text": text,
                    "source": payload.get("source", ""),
                    "filepath": payload.get("filepath", ""),
                    "chunk_index": payload.get("chunk_index"),
                    "collection": collection_name,
                    "filename": payload.get("filename", "unknown"),
                    "section": payload.get("section", ""),
                    "chunk_type": payload.get("chunk_type", "chunk"),
                    "page_number": payload.get("page_number"),
                    "parser": payload.get("parser", "unknown"),
                    "sparse_model": payload.get("sparse_model", ""),
                    "parent_id": payload.get("parent_id"),
                    "parent_text": payload.get("parent_text"),
                    "section_path": payload.get("section_path"),
                    "content_hash": payload.get("content_hash", ""),
                    "parser_version": payload.get("parser_version", ""),
                    "chunker_version": payload.get("chunker_version", ""),
                    "embedding_model": payload.get("embedding_model", ""),
                    "paths": payload.get("paths", []),
                })
        
        if debug:
            print(f"  [HYBRID] Got {len(formatted)} results from HTTP RRF")
        
        return formatted
        
    except Exception as e:
        if debug:
            print(f"  [HYBRID] HTTP error: {e}")
        return None

def hybrid_search(query, top_k=5, alpha=0.5, hyde_embedding=None, collection=None, dense_vector=None, sparse_vector=None):
    """Hybrid search with native Qdrant RRF or legacy fallback

    Args:
        query: Search query
        top_k: Number of results
        alpha: Legacy RRF alpha (ignored in native mode)
        hyde_embedding: Optional HyDE embedding
        collection: Optional collection name override (defaults to COLLECTION_NAME)
        dense_vector: Optional precomputed dense query vector
        sparse_vector: Optional precomputed sparse query vector

    Returns:
        list: Search results with rrf_score, text, metadata
    """
    config = _get_hybrid_config()
    debug = os.environ.get("DEBUG", "false").lower() == "true"

    # Check if native mode is enabled
    if config["sparse_enabled"] and config["hybrid_mode"] == "native":
        # Try client first
        if _is_client_available():
            results = _hybrid_search_client(query, top_k, hyde_embedding, collection, dense_vector, sparse_vector)
            if results is not None:
                return results

        # Fallback to HTTP
        results = _hybrid_search_http(query, top_k, hyde_embedding, collection, dense_vector, sparse_vector)
        if results is not None:
            return results

        if debug:
            print("  [HYBRID] Native search failed, falling back to legacy")

    # Legacy fallback
    from hybrid_search_legacy import hybrid_search as legacy_search
    return legacy_search(query, top_k, alpha, hyde_embedding, collection)

_ANCHOR_STOPWORDS = set("""
le la les un une des du de au aux et ou mais donc or ni car que qui quoi quel
quelle quels quelles est sont etre sur sous dans avec sans pour par vers chez
entre plus moins tres comment pourquoi quand combien fait faire faut peut
the what how who where when which does do is are of to in on for and
""".split())
_ANCHOR_BONUS = 0.10
_ANCHOR_MIN_RATIO = 0.5
# No-anchor case: keep only chunks close to the best cross-encoder score so
# weak chunks from unrelated folders do not fill the top_k list.
_MIX_MARGIN = 0.95

def _match_tokens(text):
    """Lowercase, unaccented alphanumeric tokens for filename/path matching."""
    text = unicodedata.normalize("NFKD", text or "")
    text = text.encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]+", text))

def _anchor_ratio(query, items):
    """Share of a collection's top chunks whose filename/path names a query term."""
    if not query:
        return 0.0
    query_tokens = {
        t for t in _match_tokens(query)
        if len(t) >= 3 and t not in _ANCHOR_STOPWORDS
    }
    if not query_tokens:
        return 0.0
    top = sorted(items, key=lambda r: float(r.get("rerank_score", 0) or 0), reverse=True)[:5]
    hits = 0
    for item in top:
        meta = " ".join(str(item.get(key, "") or "") for key in ("filename", "filepath", "source"))
        meta_tokens = _match_tokens(meta)
        # A query word also matches inside a joined path token, e.g. "Kevin"
        # inside "contrat-KevinBOUTAMINE".
        if any(q in tok for q in query_tokens for tok in meta_tokens):
            hits += 1
    return hits / len(top)

def _rank_by_best_collection(chunks, query=None):
    """Put chunks from the strongest collection first.

    Fan-out searches unrelated folders, so a weak match in another folder can
    slip into the top_k list next to strong matches. Score each collection by
    the mean of its two best cross-encoder scores and promote the winner.
    A collection whose top chunks name a query word in their filename or path
    gets a small bonus, because a stray book in a wrong folder can otherwise
    outscore the folder that is really about the topic. If the winner has no
    anchor match, all chunks are ranked by cross-encoder score; chunks from
    other collections are kept only if their score is at least _MIX_MARGIN
    times the winner's best score, so only strong outside evidence mixes in.
    """
    by_collection = {}
    for chunk in chunks:
        by_collection.setdefault(chunk.get("collection", ""), []).append(chunk)
    if len(by_collection) <= 1:
        return chunks

    def strength(items):
        scores = sorted((float(i.get("rerank_score", 0) or 0) for i in items), reverse=True)
        top = scores[:2]
        value = sum(top) / len(top)
        if query and _anchor_ratio(query, items) >= _ANCHOR_MIN_RATIO:
            value += _ANCHOR_BONUS
        return value

    winner = max(by_collection, key=lambda name: strength(by_collection[name]))
    # When the winner has no filename/path anchor, its lead is weak: rank all
    # collections together by cross-encoder score so a strong chunk from
    # another folder is not hidden behind weak chunks of the winner.
    if not (query and _anchor_ratio(query, by_collection[winner]) >= _ANCHOR_MIN_RATIO):
        winner_chunks = by_collection[winner]
        best = max((float(r.get("rerank_score", 0) or 0) for r in winner_chunks), default=0.0)
        cutoff = best * _MIX_MARGIN if best > 0 else float("-inf")
        kept = [
            r for r in chunks
            if r.get("collection") == winner or float(r.get("rerank_score", 0) or 0) >= cutoff
        ]
        return sorted(kept, key=lambda r: float(r.get("rerank_score", 0) or 0), reverse=True)
    winners = by_collection.pop(winner)
    others = [chunk for items in by_collection.values() for chunk in items]
    winners.sort(key=lambda r: float(r.get("rerank_score", 0) or 0), reverse=True)
    others.sort(key=lambda r: float(r.get("rerank_score", 0) or 0), reverse=True)
    return winners + others

def hybrid_search_all_collections(query, top_k=5, alpha=0.5, hyde_embedding=None, base_collection=None):
    """Fan out hybrid search across every collection for this dataset (one per
    top-level documents folder), merge results, and keep only the top_k best
    by rrf_score. Used for the "no --source given" first-level query tier.

    Args:
        query: Search query
        top_k: Number of results to keep after merging
        alpha: Legacy RRF alpha (ignored in native mode)
        hyde_embedding: Optional HyDE embedding
        base_collection: Base collection name (defaults to COLLECTION_NAME)

    Returns:
        list: Merged, best-scoring search results with rrf_score, text, metadata
    """
    from collection_utils import list_ingest_collections
    from qdrant_client_helper import get_client

    config = _get_hybrid_config()
    base_collection = base_collection or config["collection"]
    debug = os.environ.get("DEBUG", "false").lower() == "true"

    client, _mode = get_client()
    collections = list_ingest_collections(client, base_collection) if client else [base_collection]

    if debug:
        print(f"  [HYBRID] Fanning out across collections: {', '.join(collections)}")

    # Fetch a wider pool per collection so the cross-encoder can promote a
    # chunk that has a low RRF rank inside its own collection.
    pool_k = _int_env("FANOUT_POOL_PER_COLLECTION", max(top_k * 2, 8))

    # Embed the query once, then reuse the same vectors for every collection.
    pre_dense = pre_sparse = None
    if config["sparse_enabled"] and config["hybrid_mode"] == "native":
        pre_dense = hyde_embedding if hyde_embedding is not None else _get_dense_embedding(query)
        pre_sparse = _get_sparse_embedding(query)

    merged = []
    for name in collections:
        try:
            results = hybrid_search(query, pool_k, alpha, hyde_embedding, collection=name,
                                    dense_vector=pre_dense, sparse_vector=pre_sparse)
        except Exception as e:
            if debug:
                print(f"  [HYBRID] Skipping collection {name}: {e}")
            continue
        for r in results or []:
            r["collection"] = name
        merged.extend(results or [])

    merged.sort(key=lambda r: r.get("rrf_score", 0), reverse=True)
    merged_count = len(merged)

    # Cap the candidate count sent to the slow cross-encoder.
    max_candidates = _int_env("FANOUT_RERANK_MAX_CANDIDATES", max(pool_k * 2, 12))
    if merged_count > max_candidates:
        merged = merged[:max_candidates]

    # Fan-out RRF scores come from separate collections, so a sparse-only hit
    # in one collection can tie with a relevant hit in another. Re-score the
    # merged candidates with the cross-encoder so the best evidence wins
    # before keeping top_k. Falls back to RRF order if the reranker is not
    # available (or the gate reranker is disabled).
    if merged and os.environ.get("ADAPTIVE_GATE_RERANK_ENABLED", "true").lower() == "true":
        try:
            from post_retrieval import rerank_chunks
            reranked = rerank_chunks(query, merged, top_k=None)
            if reranked and any("rerank_score" in c for c in reranked):
                merged = _rank_by_best_collection(reranked, query=query)
        except Exception as e:
            if debug:
                print(f"  [HYBRID] Fan-out rerank skipped: {e}")

    if debug:
        print(f"  [HYBRID] Merged {merged_count} results across {len(collections)} collection(s), keeping top {top_k}")

    return merged[:top_k]

def get_hybrid_mode():
    """Get current hybrid search mode"""
    config = _get_hybrid_config()
    
    if not config["sparse_enabled"]:
        return "legacy (sparse disabled)"
    
    if config["hybrid_mode"] != "native":
        return "legacy (mode: " + config["hybrid_mode"] + ")"
    
    if _is_client_available():
        return "native (gRPC)"
    
    return "native (HTTP)"
