"""Hybrid search: Dense vectors + BM25 with Reciprocal Rank Fusion
Legacy module preserved for fallback when SPARSE_EMBED_ENABLED=false
"""
import os
import re
import pickle
import requests

def get_embedding(text):
    """Get embedding using FastEmbed (primary) or Ollama (fallback)"""
    fastembed_enabled = os.environ.get("FEATURE_FASTEMBED_ENABLED", "true") == "true"
    
    if fastembed_enabled:
        try:
            from embedding_helper import get_embedding as fe_embed, is_fastembed_available
            if is_fastembed_available():
                embedding = fe_embed(text[:8000])
                if embedding:
                    return embedding
        except ImportError:
            pass
    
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

def bm25_search(query, top_k=10):
    """BM25 keyword search"""
    try:
        with open("cache/bm25_index.pkl", "rb") as f:
            data = pickle.load(f)
        
        bm25 = data["bm25"]
        doc_ids = data["doc_ids"]
        
        tokens = re.findall(r'\b\w+\b', query.lower())
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by'}
        tokens = [t for t in tokens if len(t) > 2 and t not in stopwords]
        
        if not tokens:
            return []
        
        scores = bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        return [(doc_ids[i], float(scores[i])) for i in top_indices if scores[i] > 0]
    except Exception as e:
        return []

def vector_search(query_or_embedding, top_k=10, collection=None):
    """Dense vector search in Qdrant"""
    debug = os.environ.get("DEBUG", "false").lower() == "true"

    if isinstance(query_or_embedding, str):
        embedding = get_embedding(query_or_embedding)
    else:
        embedding = query_or_embedding

    if not embedding:
        if debug:
            print("  [VECTOR] No embedding generated")
        return []

    qdrant = os.environ.get("QDRANT_HOST", "http://localhost:6333")
    collection = collection or os.environ.get("COLLECTION_NAME", "documents")
    
    try:
        resp = requests.post(
            f"{qdrant}/collections/{collection}/points/search",
            json={
                "vector": embedding,
                "limit": top_k,
                "with_payload": True
            },
            timeout=30
        )
        if resp.status_code == 200:
            results = resp.json().get("result", [])
            if debug:
                print(f"  [VECTOR] Got {len(results)} results from Qdrant")
            return [(r["id"], r["score"], r.get("payload", {})) for r in results]
        else:
            if debug:
                print(f"  [VECTOR] Qdrant error: {resp.status_code}")
    except Exception as e:
        if debug:
            print(f"  [VECTOR] Exception: {e}")
    return []

def fetch_payloads(doc_ids, collection=None):
    """Fetch payloads for document IDs from Qdrant"""
    if not doc_ids:
        return {}

    debug = os.environ.get("DEBUG", "false").lower() == "true"
    qdrant = os.environ.get("QDRANT_HOST", "http://localhost:6333")
    collection = collection or os.environ.get("COLLECTION_NAME", "documents")
    
    payloads = {}
    try:
        resp = requests.post(
            f"{qdrant}/collections/{collection}/points",
            json={"ids": list(doc_ids), "with_payload": True},
            timeout=30
        )
        
        if resp.status_code == 200:
            result = resp.json().get("result", [])
            for point in result:
                pid = point.get("id")
                payload = point.get("payload", {})
                if pid and payload:
                    payloads[pid] = payload
    except Exception as e:
        if debug:
            print(f"  [FETCH] Exception: {e}")
    
    return payloads

def hybrid_search(query, top_k=5, alpha=0.5, hyde_embedding=None, collection=None):
    """Combine BM25 and vector search using Reciprocal Rank Fusion."""
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    k = 60

    if hyde_embedding is not None:
        vector_results = vector_search(hyde_embedding, top_k * 2, collection)
    else:
        vector_results = vector_search(query, top_k * 2, collection)
    
    if debug:
        print(f"  [HYBRID] Vector search returned {len(vector_results)} results")
    
    bm25_results = bm25_search(query, top_k * 2)
    
    if debug:
        print(f"  [HYBRID] BM25 search returned {len(bm25_results)} results")
    
    rrf_scores = {}
    payloads = {}
    
    for rank, item in enumerate(vector_results):
        if len(item) >= 3:
            doc_id, score, payload = item[0], item[1], item[2]
        else:
            continue
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (1 - alpha) / (k + rank + 1)
        if payload and payload.get("text"):
            payloads[doc_id] = payload
    
    bm25_ids_to_fetch = set()
    for rank, item in enumerate(bm25_results):
        if len(item) >= 2:
            doc_id, score = item[0], item[1]
        else:
            continue
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + alpha / (k + rank + 1)
        if doc_id not in payloads:
            bm25_ids_to_fetch.add(doc_id)
    
    if bm25_ids_to_fetch:
        fetched = fetch_payloads(bm25_ids_to_fetch, collection)
        payloads.update(fetched)
    
    # Filename boosting
    query_terms = set(re.findall(r'\b\w{3,}\b', query.lower()))
    
    for doc_id in rrf_scores:
        payload = payloads.get(doc_id, {})
        filename = payload.get("filename", "").lower()
        filename_terms = set(re.findall(r'\b\w{3,}\b', filename))
        matches = query_terms & filename_terms
        
        if matches:
            boost = 1.0 + (0.5 * len(matches))
            rrf_scores[doc_id] *= boost
    
    sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    results = []
    for doc_id, score in sorted_results:
        payload = payloads.get(doc_id, {})
        text = payload.get("text", "")
        if text:
            results.append({
                "id": doc_id,
                "rrf_score": score,
                "text": text,
                "source": payload.get("source", ""),
                "filepath": payload.get("filepath", ""),
                "chunk_index": payload.get("chunk_index"),
                "collection": collection or os.environ.get("COLLECTION_NAME", "documents"),
                "filename": payload.get("filename", "unknown"),
                "section": payload.get("section", ""),
                "chunk_type": payload.get("chunk_type", "chunk"),
                "parser": payload.get("parser", "unknown"),
                "parent_id": payload.get("parent_id"),
                "parent_text": payload.get("parent_text"),
                "section_path": payload.get("section_path"),
                "content_hash": payload.get("content_hash", ""),
                "parser_version": payload.get("parser_version", ""),
                "chunker_version": payload.get("chunker_version", ""),
                "embedding_model": payload.get("embedding_model", ""),
                "paths": payload.get("paths", []),
            })
    
    return results
