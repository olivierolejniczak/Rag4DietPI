"""Post-retrieval: Reranking, CRAG, RSE, Context Window, Diversity

ragas BUGFIX: FlashRank rerank_score extraction
- FlashRank returns RerankResult objects with .score attribute
- Previous code used result.get("score", 0) which returned 0
- Now checks hasattr(result, 'score') first
"""
import os
import re
import hashlib

_reranker = None
# Per-process score cache: the same query is reranked on the fan-out candidates
# and then again by the gate, so reuse scores for identical (model, query, text).
_score_cache = {}

def get_reranker():
    """Lazy-load FlashRank reranker"""
    global _reranker
    if _reranker is None:
        try:
            from flashrank import Ranker, RerankRequest
            model = os.environ.get("RERANK_MODEL", "rank-T5-flan")
            cache_dir = os.environ.get("RERANK_CACHE_DIR", "./cache/flashrank")
            os.makedirs(cache_dir, exist_ok=True)
            _reranker = Ranker(model_name=model, cache_dir=cache_dir)
        except ImportError:
            _reranker = False
        except Exception:
            _reranker = False
    return _reranker

def rerank_chunks(query, chunks, top_k=None):
    """Rerank chunks using FlashRank cross-encoder.
    
    ragas BUGFIX: Correctly extract score from RerankResult objects.
    FlashRank returns objects with .score attribute, not dicts.
    """
    if not chunks:
        return []
    
    reranker = get_reranker()
    if not reranker:
        return chunks
    
    try:
        from flashrank import RerankRequest
        
        model = os.environ.get("RERANK_MODEL", "rank-T5-flan")
        texts = []
        passages = []
        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
            text = text[:1000]
            texts.append(text)
            if (model, query, text) not in _score_cache:
                passages.append({"id": i, "text": text})
        
        if passages:
            request = RerankRequest(query=query, passages=passages)
            results = reranker.rerank(request)
            for result in results:
                # ragas FIX: Handle both RerankResult objects and dicts
                if hasattr(result, 'id'):
                    idx = result.id
                elif isinstance(result, dict):
                    idx = result.get("id", 0)
                else:
                    idx = 0
                if isinstance(idx, int) and 0 <= idx < len(chunks):
                    if hasattr(result, 'score'):
                        score = float(result.score)
                    elif isinstance(result, dict):
                        score = float(result.get("score", 0))
                    else:
                        score = 0.0
                    _score_cache[(model, query, texts[idx])] = score
            if len(_score_cache) > 4000:
                _score_cache.clear()
        
        reranked = []
        for i, chunk in enumerate(chunks):
            chunk = chunk.copy() if isinstance(chunk, dict) else {"text": chunk}
            chunk["rerank_score"] = float(_score_cache.get((model, query, texts[i]), 0.0))
            reranked.append(chunk)
        reranked.sort(key=lambda c: c["rerank_score"], reverse=True)
        
        if top_k:
            reranked = reranked[:top_k]
        
        return reranked
    except Exception as e:
        debug = os.environ.get("DEBUG", "false").lower() == "true"
        if debug:
            print(f"[RERANK] Error: {e}")
        return chunks


def evaluate_retrieval_quality(query, chunks, threshold=0.4):
    """Evaluate if retrieved chunks are relevant enough."""
    if not chunks:
        return False, 0.0
    
    query_words = set(query.lower().split())
    
    total_score = 0
    for chunk in chunks:
        text = chunk.get("text", "").lower() if isinstance(chunk, dict) else str(chunk).lower()
        chunk_words = set(text.split())
        overlap = len(query_words & chunk_words) / max(len(query_words), 1)
        # ragas: Check both score types
        score = chunk.get("rerank_score") or chunk.get("rrf_score") or 0
        total_score += overlap * 0.5 + float(score) * 0.5
    
    avg_score = total_score / len(chunks)
    return avg_score >= threshold, avg_score

def crag_process(query, chunks, config):
    """CRAG: If retrieval quality is low, trigger web search."""
    threshold = config.get("crag_threshold", 0.4)
    is_sufficient, score = evaluate_retrieval_quality(query, chunks, threshold)
    
    if is_sufficient:
        return chunks, False, []
    
    from web_search import search_web
    web_results = search_web(query, max_results=3)
    
    return chunks, True, web_results

def extract_relevant_segments(query, text, max_segments=3, segment_size=200):
    """Extract most relevant segments from a chunk."""
    if not text:
        return text
    
    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) <= 3:
        return text
    
    query_words = set(query.lower().split())
    
    scored = []
    for i, sent in enumerate(sentences):
        sent_words = set(sent.lower().split())
        overlap = len(query_words & sent_words)
        position_bonus = 0.1 * (1 - i / len(sentences))
        scored.append((overlap + position_bonus, i, sent))
    
    scored.sort(reverse=True)
    top_indices = sorted([s[1] for s in scored[:max_segments]])
    
    segments = [sentences[i] for i in top_indices]
    return ' '.join(segments)

def apply_rse(query, chunks):
    """Apply RSE to all chunks"""
    result = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            new_chunk = chunk.copy()
            new_chunk["text"] = extract_relevant_segments(query, chunk.get("text", ""))
            result.append(new_chunk)
        else:
            result.append(extract_relevant_segments(query, str(chunk)))
    return result

def expand_context_window(chunks, window_size=1):
    """Fetch surrounding chunks for context.

    Uses each chunk's own collection and document key (filepath, or source for
    older payloads) so neighbour lookup works across per-folder collections.
    """
    if window_size == 0 or not chunks:
        return chunks
    
    import requests
    qdrant = os.environ.get("QDRANT_HOST", "http://localhost:6333")
    
    expanded = []
    seen_ids = set()
    
    for chunk in chunks:
        if not isinstance(chunk, dict):
            expanded.append(chunk)
            continue
        
        chunk_id = chunk.get("id")
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)
        
        file_ref = chunk.get("filepath") or chunk.get("source", "")
        file_key = "filepath" if chunk.get("filepath") else "source"
        try:
            chunk_idx = int(chunk.get("chunk_index", -1))
        except (TypeError, ValueError):
            chunk_idx = -1
        
        if not file_ref or chunk_idx < 0:
            expanded.append(chunk)
            continue
        
        collection = chunk.get("collection") or os.environ.get("COLLECTION_NAME", "documents")
        
        try:
            neighbor_texts = []
            
            for offset in range(-window_size, window_size + 1):
                if offset == 0:
                    continue
                
                resp = requests.post(
                    f"{qdrant}/collections/{collection}/points/scroll",
                    json={
                        "filter": {
                            "must": [
                                {"key": file_key, "match": {"value": file_ref}},
                                {"key": "chunk_index", "match": {"value": chunk_idx + offset}}
                            ]
                        },
                        "limit": 1,
                        "with_payload": True
                    },
                    timeout=10
                )
                
                if resp.status_code == 200:
                    points = resp.json().get("result", {}).get("points", [])
                    if points:
                        neighbor_text = points[0].get("payload", {}).get("text", "")
                        if neighbor_text:
                            neighbor_texts.append((offset, neighbor_text))
            
            if neighbor_texts:
                neighbor_texts.sort()
                all_texts = [t for _, t in neighbor_texts if _ < 0]
                all_texts.append(chunk.get("text", ""))
                all_texts.extend([t for _, t in neighbor_texts if _ > 0])
                
                expanded_chunk = chunk.copy()
                expanded_chunk["text"] = "\n\n".join(all_texts)
                expanded_chunk["context_expanded"] = True
                expanded.append(expanded_chunk)
            else:
                expanded.append(chunk)
        except Exception:
            expanded.append(chunk)
    
    return expanded

def apply_diversity_filter(chunks, threshold=0.85):
    """Remove near-duplicate chunks based on text similarity."""
    if not chunks or len(chunks) <= 1:
        return chunks
    
    def jaccard_similarity(text1, text2):
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0
        return len(words1 & words2) / len(words1 | words2)
    
    filtered = [chunks[0]]
    for chunk in chunks[1:]:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        is_duplicate = False
        
        for existing in filtered:
            existing_text = existing.get("text", "") if isinstance(existing, dict) else str(existing)
            if jaccard_similarity(text, existing_text) >= threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            filtered.append(chunk)

    return filtered


def resolve_parents(chunks):
    """parent/child: swap each chunk's text for its parent section's text.

    Rerank/CRAG scoring already happened against the precise child text
    (kept in "child_text"/"rerank_score" etc.) - this only runs right before
    context assembly, to trade retrieval precision for generation recall.
    Chunks lacking a parent_id (old collections, or ingested with
    PARENT_CHUNKING_ENABLED=false) pass through unchanged.

    Also collapses multiple children that share the same parent_id into a
    single context block, so one section isn't injected twice when two
    neighboring children both make the top-k (see also apply_diversity_filter).
    """
    if not chunks:
        return chunks

    resolved = []
    seen_parent_ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            resolved.append(chunk)
            continue

        parent_id = chunk.get("parent_id")
        parent_text = chunk.get("parent_text")
        if not parent_id or not parent_text:
            resolved.append(chunk)
            continue

        if parent_id in seen_parent_ids:
            continue
        seen_parent_ids.add(parent_id)

        new_chunk = chunk.copy()
        new_chunk["child_text"] = chunk.get("text", "")
        new_chunk["text"] = parent_text
        resolved.append(new_chunk)

    return resolved
