"""Main RAG query pipeline (multipass)

Feature Lifecycle:
  multipass: Multi-pass retrieval (hypothetical title, query rewrite, ensemble)
  citations: Citations in --full mode
  hybrid: SparseEmbed + Native Qdrant hybrid RRF
  client: QdrantClient native gRPC
  Unstructured.io unified parsing
  fastembed: FastEmbed ONNX embeddings
  SmartChunker + DeepDoc parsing
  quality: Quality Feedback Loop
"""
import os
import sys
import time

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_helper import llm_generate, get_embedding, get_debug_info, reset_debug_info, _resolve_model
from query_enhancement import (
    generate_hyde_document, generate_stepback_query, decompose_query, classify_query,
    generate_hypothetical_title, rewrite_query_multi, collect_query_variants,
    preprocess_query,  # dedup
    pseudo_relevance_expand,
)
from hybrid_search import hybrid_search, hybrid_search_all_collections, get_hybrid_mode
from collection_utils import collection_for_source
from post_retrieval import rerank_chunks, crag_process, apply_rse, expand_context_window, apply_diversity_filter, resolve_parents
from generation import generate_answer, verify_grounding, is_non_answer
from quality_ledger import QualityLedger, compute_retrieval_confidence, compute_answer_coverage, compute_entity_coverage
from memory import ConversationMemory
from query_cache import QueryCache

def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

# reflection: LLM-tier ladder for escalation, cheapest first. Mirrors the
# mode names llm_helper._resolve_model() understands (quick/default/deep).
_TIER_LADDER = ["quick", "default", "deep"]

def _current_llm_tier():
    """Which rung of _TIER_LADDER QUERY_MODE_ACTIVE currently resolves to."""
    mode = os.environ.get("QUERY_MODE_ACTIVE", os.environ.get("QUERY_MODE_DEFAULT", "default"))
    if mode in ("quick", "ultrafast", "fast"):
        return "quick"
    if mode in ("deep", "research", "comprehensive"):
        return "deep"
    return "default"

def _float_env(key, default):
    """float() an env var, tolerating a missing/blank/invalid value."""
    try:
        return float(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return float(default)

def get_config():
    """Get query configuration from environment."""
    return {
        # Feature flags
        "hyde_enabled": os.environ.get("HYDE_ENABLED", "false").lower() == "true",
        "stepback_enabled": os.environ.get("STEPBACK_ENABLED", "false").lower() == "true",
        "subquery_enabled": os.environ.get("SUBQUERY_ENABLED", "false").lower() == "true",
        "query_classification_enabled": os.environ.get("QUERY_CLASSIFICATION_ENABLED", "false").lower() == "true",
        "rerank_enabled": os.environ.get("RERANK_ENABLED", "false").lower() == "true",
        "crag_enabled": os.environ.get("CRAG_ENABLED", "false").lower() == "true",
        "web_search_enabled": os.environ.get("WEB_SEARCH_ENABLED", "true").lower() == "true",
        "rse_enabled": os.environ.get("RSE_ENABLED", "false").lower() == "true",
        "context_window_enabled": os.environ.get("CONTEXT_WINDOW_ENABLED", "false").lower() == "true",
        "parent_expansion_enabled": os.environ.get("PARENT_EXPANSION_ENABLED", "false").lower() == "true",
        "diversity_filter_enabled": os.environ.get("DIVERSITY_FILTER_ENABLED", "false").lower() == "true",
        "grounding_check_enabled": os.environ.get("GROUNDING_CHECK_ENABLED", "false").lower() == "true",
        "citations_enabled": os.environ.get("CITATIONS_ENABLED", "false").lower() == "true",
        "memory_enabled": os.environ.get("MEMORY_ENABLED", "true").lower() == "true",
        "cache_enabled": os.environ.get("QUERY_CACHE_ENABLED", "true").lower() == "true",
        "quality_ledger_enabled": os.environ.get("QUALITY_LEDGER_ENABLED", "true").lower() == "true",
        "abstention_enabled": os.environ.get("ABSTENTION_ENABLED", "true").lower() == "true",
        # adaptive: escalating cascade (rag -> multipass -> web -> full) driven by confidence
        "adaptive_enabled": os.environ.get("ADAPTIVE_ENABLED", "false").lower() == "true",
        # adaptive gate: FlashRank cross-encoder scoring, separate from the
        # optional post-retrieval rerank pass (RERANK_ENABLED). Set false to
        # skip it and fall back to the lexical heuristic.
        "gate_rerank_enabled": os.environ.get("ADAPTIVE_GATE_RERANK_ENABLED", "true").lower() == "true",
        
        # multipass: Multi-pass retrieval flags
        "hypothetical_title_enabled": os.environ.get("HYPOTHETICAL_TITLE_ENABLED", "false").lower() == "true",
        "query_rewrite_enabled": os.environ.get("QUERY_REWRITE_ENABLED", "false").lower() == "true",
        "multipass_enabled": os.environ.get("MULTIPASS_ENABLED", "false").lower() == "true",
        
        # Parameters
        "top_k": _int_env("TOP_K", _int_env("DEFAULT_TOP_K", 5)),
        "rerank_top_k": _int_env("RERANK_TOP_K", 10),
        "context_window_size": _int_env("CONTEXT_WINDOW_SIZE", 1),
        "diversity_threshold": _float_env("DIVERSITY_THRESHOLD", 0.85),
        "crag_threshold": _float_env("CRAG_THRESHOLD", _float_env("CRAG_MIN_RELEVANCE", 0.4)),
        "grounding_threshold": _float_env("GROUNDING_THRESHOLD", 0.5),
        "max_context_chars": _int_env("MAX_CONTEXT_CHARS_OVERRIDE", _int_env("MAX_CONTEXT_CHARS", 5000)),
        "num_predict": _int_env("NUM_PREDICT_OVERRIDE", _int_env("NUM_PREDICT", 500)),
        "confidence_threshold": _float_env("RETRIEVAL_CONFIDENCE_MIN", 0.3),
        "coverage_threshold": _float_env("ANSWER_COVERAGE_MIN", 0.2),
        # adaptive: gate is the cross-encoder reranker score (0..1). Escalate to
        # the next tier while it stays below escalate_threshold; abstain only if
        # the best tier stays below abstention_floor (answer whenever there is a
        # minimally relevant chunk). max_tier caps the ladder (0..3).
        "escalate_threshold": _float_env("ESCALATE_CONFIDENCE_MIN", 0.30),
        "abstention_floor": _float_env("ABSTENTION_MIN", 0.05),
        "max_tier": _int_env("MAX_TIER", 3),

        # reflection: separate axis from the retrieval cascade above - escalates
        # the LLM tier itself (quick -> default -> deep) when a groundedness
        # check on the generated answer is uncertain, instead of retrying the
        # same (possibly under-powered) model. Gated by should_verify() so the
        # extra verification call only fires for high-stakes queries (or when
        # REFLECTION_ALWAYS=true), keeping the cost near zero for normal queries.
        "tier_escalation_enabled": os.environ.get("REFLECTION_ENABLED", "false").lower() == "true",
        "tier_escalation_confidence_threshold": _float_env("REFLECTION_CONFIDENCE_THRESHOLD", 0.7),
        "tier_escalation_max_retries": _int_env("REFLECTION_MAX_RETRIES", 1),
        "abstention_message": os.environ.get("ABSTENTION_MESSAGE", 
            "Je n'ai pas assez d'informations fiables pour repondre avec confiance."),
        
        # Hybrid search (hybrid)
        "sparse_enabled": os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true",
        "hybrid_mode": os.environ.get("HYBRID_SEARCH_MODE", "native"),
        
        # multipass: Multi-pass parameters
        "multipass_variants": _int_env("MULTIPASS_VARIANTS", 3),

        # collections: explicit --source folder name (query.sh), or blank to
        # fan out across every per-folder collection and keep the best results.
        "source": os.environ.get("SOURCE", ""),
    }

def _build_variants(query, config, verbose):
    """Return (enhanced_queries, hyde_embedding) for one configuration."""
    hyde_embedding = None
    enhanced_queries = [query]

    if config["query_classification_enabled"]:
        query_type = classify_query(query)
        if verbose:
            print(f"[CLASSIFY] Type: {query_type}")

    if config["multipass_enabled"]:
        enhanced_queries = collect_query_variants(query, config)
        if verbose:
            print(f"[MULTIPASS] Variants ({len(enhanced_queries)})")
            for i, v in enumerate(enhanced_queries[:5]):
                print(f"  [{i+1}] {v[:80]}...")
    else:
        if config["hypothetical_title_enabled"]:
            hypo_title = generate_hypothetical_title(query)
            if hypo_title and hypo_title != query:
                enhanced_queries.append(hypo_title)
        if config["query_rewrite_enabled"]:
            for rw in rewrite_query_multi(query, 3):
                if rw and rw != query and rw not in enhanced_queries:
                    enhanced_queries.append(rw)
        if config["stepback_enabled"]:
            stepback = generate_stepback_query(query)
            if stepback and stepback != query:
                enhanced_queries.append(stepback)
        if config["subquery_enabled"]:
            enhanced_queries.extend(decompose_query(query))

    if config["hyde_enabled"]:
        hyde_doc = generate_hyde_document(query)
        if hyde_doc and hyde_doc != query:
            hyde_embedding = get_embedding(hyde_doc)
            if verbose:
                print(f"[HYDE] Generated: {hyde_doc[:100]}...")

    return enhanced_queries, hyde_embedding


def _search(query, top_k, hyde_embedding, config):
    """Search a single explicit --source collection, or fan out across every
    per-folder collection and keep only the best-scoring results when no
    --source was given."""
    if config.get("source"):
        collection = collection_for_source(config["source"], os.environ.get("COLLECTION_NAME", "documents"))
        return hybrid_search(query, top_k=top_k, hyde_embedding=hyde_embedding, collection=collection)
    return hybrid_search_all_collections(query, top_k=top_k, hyde_embedding=hyde_embedding)


def _retrieve(query, config, verbose):
    """Full retrieval + post-processing for one configuration; returns chunks."""
    enhanced_queries, hyde_embedding = _build_variants(query, config, verbose)

    all_chunks = []
    if config["multipass_enabled"]:
        max_variants = min(config["multipass_variants"], len(enhanced_queries))
        for i, eq in enumerate(enhanced_queries[:max_variants]):
            all_chunks.extend(_search(
                eq, 3, hyde_embedding if i == 0 else None, config))
    else:
        for eq in enhanced_queries[:3]:
            all_chunks.extend(_search(
                eq, config["top_k"],
                hyde_embedding if eq == query else None, config))

    # Deduplicate by ID
    seen_ids = set()
    unique_chunks = []
    for chunk in all_chunks:
        chunk_id = chunk.get("id")
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            unique_chunks.append(chunk)

    if config["multipass_enabled"] and len(unique_chunks) > config["top_k"]:
        unique_chunks = rerank_chunks(query, unique_chunks, top_k=config["rerank_top_k"])

    chunks = unique_chunks[:config["top_k"] * 2]

    # Post-retrieval processing
    if config["rerank_enabled"]:
        chunks = rerank_chunks(query, chunks, top_k=config["rerank_top_k"])
    if config["diversity_filter_enabled"]:
        chunks = apply_diversity_filter(chunks, config["diversity_threshold"])
    if config["context_window_enabled"]:
        chunks = expand_context_window(chunks, config["context_window_size"])
    if config["parent_expansion_enabled"]:
        chunks = resolve_parents(chunks)
    if config["rse_enabled"]:
        chunks = apply_rse(query, chunks)

    return chunks


# Hosts that only give word definitions. A question in plain French ("Combien
# ...", "Quand ...") sends these to the top of the web tier, but they never
# hold an answer about the user's documents.
_WEB_DICTIONARY_HOSTS = (
    "lerobert.com", "larousse.fr", "wiktionary.org", "wordreference.com",
    "reverso.net", "linguee.", "dict.cc", "deepl.com", "definitions.net",
    "le-dictionnaire.com", "lalanguefrancaise.com", "cnrtl.fr",
    "linternaute.fr/dictionnaire", "dictionnaire.leparisien.fr",
    "collinsdictionary.com",
)


def _is_dictionary_result(result):
    url = str(result.get("url", "") or "").lower()
    host_path = url.split("://", 1)[-1]
    return any(h in host_path for h in _WEB_DICTIONARY_HOSTS)


def _filter_web_results(results):
    """Drop dictionary and translation pages from web search results."""
    return [r for r in (results or []) if not _is_dictionary_result(r)]


def _web_search(query, verbose):
    """Run a web search, returning the raw results list."""
    from web_search import search_web
    results = search_web(query, max_results=3)
    filtered = _filter_web_results(results)
    if verbose and len(filtered) != len(results):
        print(f"[WEB] Dropped {len(results) - len(filtered)} dictionary result(s)")
    results = filtered
    if verbose:
        print(f"[WEB] {len(results)} results")
        for wr in results[:3]:
            print(f"  - [{wr.get('engine', '?')}] {wr.get('title', '')[:60]}")
            print(f"    {wr.get('url', '')[:80]}")
    return results


def _add_web_chunks(chunks, web_results):
    """Append web results as synthetic chunks scored on the RAG score scale."""
    rag_scores = [
        float(c.get("rerank_score") or c.get("rrf_score") or 0)
        for c in chunks if isinstance(c, dict)
    ]
    web_score = max(rag_scores) if rag_scores else 0.5
    out = list(chunks)
    for i, wr in enumerate(web_results):
        out.append({
            "id": f"web_{i}",
            "text": f"{wr.get('title', '')}\n{wr.get('content', '')}",
            "filename": "web_search",
            "source": wr.get("url", ""),
            "rrf_score": web_score,
            "chunk_type": "web",
        })
    return out


def _gate_score(query, chunks, config):
    """Escalation/abstention gate: a semantic relevance score in [0, 1].

    Uses the cross-encoder reranker (FlashRank) when gate reranking is enabled
    (default): fast, deterministic and discriminating (relevant top chunk
    ~0.7-0.9, off-topic ~0.0). It replaces the old rank-based lexical heuristic,
    which saturated near 0.8 for every query and defeated escalation. Set
    ADAPTIVE_GATE_RERANK_ENABLED=false to skip it and use the lexical fallback.
    Reorders chunks in place so the best evidence leads answer generation.
    """
    if not chunks:
        return 0.0
    if not config.get("gate_rerank_enabled", True):
        return compute_retrieval_confidence(chunks)
    ranked = rerank_chunks(query, chunks, top_k=len(chunks))
    scored = [c for c in (ranked or []) if isinstance(c, dict) and "rerank_score" in c]
    if not scored:
        # Reranker unavailable (e.g. flashrank not installed): degrade to the
        # lexical heuristic rather than abstaining on every query.
        return compute_retrieval_confidence(chunks)
    chunks[:] = ranked
    top = max((float(c.get("rerank_score", 0) or 0) for c in scored), default=0.0)

    # adaptive: the cross-encoder can rate a chunk "relevant" on generic
    # topical overlap while missing the specific entity the query names (an
    # address, a unit code, a person). Cap the score by how many of the
    # query's own identifying tokens actually appear in the top evidence, so
    # a topically-similar-but-wrong-entity chunk still triggers escalation.
    entity_coverage = compute_entity_coverage(query, ranked)
    if entity_coverage < 1.0:
        top *= entity_coverage
        print(f"[GATE] entity coverage {entity_coverage:.2f} -> adjusted relevance {top:.3f}")
    else:
        print(f"[GATE] relevance {top:.3f}")
    return top


def _should_stop_escalation(query, chunks, improved, previous_coverage=None):
    """Stop when a tier gave no gain and did not help the evidence.

    Two cases: the top chunks already hold all query entities, or this tier
    did not raise entity coverage at all (it found no new query identifier).
    """
    if improved:
        return False
    coverage = compute_entity_coverage(query, chunks)
    if coverage >= 1.0:
        return True
    if previous_coverage is not None and coverage <= previous_coverage:
        return True
    return False


_WEAK_TAIL_RATIO = 0.75


def _drop_weak_tail(chunks):
    """Drop answer-context chunks far below the best rerank score.

    The cross-encoder ranks the top_k chunks, but a weak tail chunk can still
    distract the LLM into citing it. Keep chunks whose score is at least
    _WEAK_TAIL_RATIO times the best score (tail-only: indices stay valid).
    """
    if not chunks:
        return chunks
    scores = [
        float(c.get("rerank_score", 0) or 0)
        for c in chunks if isinstance(c, dict)
    ]
    if not scores:
        return chunks
    best = max(scores)
    if best <= 0:
        return chunks
    cutoff = best * _WEAK_TAIL_RATIO
    kept = [
        c for c in chunks
        if not isinstance(c, dict) or float(c.get("rerank_score", 0) or 0) >= cutoff
    ]
    return kept or chunks[:1]


def _print_rag_only(chunks, config):
    """Print retrieved documents without invoking the LLM (--rag-only)."""
    print("\n=== Retrieved Documents ===\n")
    for i, chunk in enumerate(chunks[:config["top_k"]], 1):
        filename = chunk.get("filename", "unknown")
        text = chunk.get("text", "")[:300]
        score = chunk.get("rrf_score", 0)
        sparse = chunk.get("sparse_model", "")
        sparse_tag = f" [sparse: {sparse}]" if sparse else ""
        collection = chunk.get("collection", "")
        collection_tag = f" [{collection}]" if collection else ""
        print(f"[{i}] {filename} (score: {score:.3f}){sparse_tag}{collection_tag}")
        print(f"    {text}...")
        print()


def main(query):
    """Main query entry point."""
    start_time = time.time()
    reset_debug_info()
    
    config = get_config()
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    verbose = os.environ.get("VERBOSE", os.environ.get("DEBUG", "false")).lower() == "true"
    rag_only = os.environ.get("RAG_ONLY", "false").lower() == "true"
    feedback = os.environ.get("FEEDBACK", "")
    
    # dedup: Apply French query preprocessing (spellcheck + normalization)
    original_query = query
    spellcheck_enabled = os.environ.get("SPELLCHECK_ENABLED", "true").lower() == "true"
    queryrewrite_enabled = os.environ.get("QUERYREWRITE_ENABLED", "true").lower() == "true"
    
    if spellcheck_enabled or queryrewrite_enabled:
        query = preprocess_query(query)
        if debug and query != original_query:
            print(f"[dedup] Query preprocessed: '{original_query}' -> '{query}'")
    
    if debug or verbose:
        print("============================================")
        print(" RAG Query dedup (French Query Optimization)")
        print("============================================")
        print(f"Query: {query}")
        if query != original_query:
            print(f"Original: {original_query}")
        print(f"Hybrid mode: {get_hybrid_mode()}")
        if config["multipass_enabled"]:
            print(f"Multi-pass: ENABLED")
        print("")
    
    # Check cache
    cache = QueryCache() if config["cache_enabled"] else None
    no_cache = os.environ.get("NO_CACHE", "false").lower() == "true"

    # Scope the cache key to the settings that change the answer, so a fast/ultra
    # answer is never served for a full/deep query (and vice versa).
    import hashlib
    _cache_sig = "|".join([
        _resolve_model(),
        str(config["num_predict"]),
        str(config["max_context_chars"]),
        str(config["top_k"]),
        str(config["rerank_top_k"]),
        str(config["source"]),
        str(config["citations_enabled"]),
        str(config["hyde_enabled"]),
        str(config["crag_enabled"]),
        str(config["rerank_enabled"]),
        str(config["multipass_enabled"]),
        str(config["web_search_enabled"]),
        str(config["adaptive_enabled"]),
        str(config["gate_rerank_enabled"]),
        str(config["max_tier"]),
        str(config["tier_escalation_enabled"]),
        str(config["sparse_enabled"]),
        str(config["hybrid_mode"]),
        os.environ.get("ANSWER_LANG", "fr"),
        os.environ.get("TEMPERATURE", ""),
        os.environ.get("QUERY_MODE_ACTIVE", ""),
    ])
    config_hash = hashlib.md5(_cache_sig.encode()).hexdigest()[:12]

    if cache and not no_cache:
        cached = cache.get(query, config_hash)
        if cached:
            if verbose:
                print("[CACHE] Hit")
            print(cached)
            return

    # Fail fast with a clear message if nothing is queryable, rather than
    # returning a bare "No relevant documents found." for every failure.
    # Ingestion writes one collection per source folder ("<base>__<slug>"), so
    # there is normally no bare base collection: validate the per-source
    # collection when --source is given, otherwise require at least one
    # per-folder collection to exist.
    from qdrant_client_helper import check_collection_status, get_client
    from collection_utils import list_ingest_collections, list_source_names
    base_collection = os.environ.get("COLLECTION_NAME", "documents")

    if config.get("source"):
        source_collection = collection_for_source(config["source"], base_collection)
        source_status = check_collection_status(collection_name=source_collection)
        if source_status["status"] == "unreachable":
            print(f"[ERROR] Qdrant is unreachable: {source_status['detail']}")
            print("Check services with: ./status.sh")
            return
        if source_status["status"] == "missing":
            client, _mode = get_client()
            available = list_source_names(client, base_collection) if client else []
            print(f"[ERROR] Unknown --source '{config['source']}' (no collection '{source_collection}').")
            if available:
                print(f"Available sources: {', '.join(available)}")
            else:
                print("No per-folder collections found yet. Ingest documents first with: ./ingest.sh")
            return
    else:
        client, _mode = get_client()
        if not client:
            print("[ERROR] Qdrant is unreachable. Check services with: ./status.sh")
            return
        if not list_ingest_collections(client, base_collection):
            print(f"[ERROR] No ingested collections found for '{base_collection}'.")
            print("Ingest documents first with: ./ingest.sh")
            return

    # Get memory context (only if relevant to current query)
    memory = ConversationMemory() if config["memory_enabled"] else None
    memory_context = ""
    if memory:
        raw_context = memory.get_context()
        if raw_context:
            # Simple relevance check: only use memory if query words appear in context
            query_words = set(query.lower().split())
            context_words = set(raw_context.lower().split())
            overlap = query_words & context_words
            # Exclude common words
            common = {"the", "a", "an", "is", "are", "was", "were", "what", "how", "why", "when", "where", "who"}
            relevant_overlap = overlap - common
            if len(relevant_overlap) >= 1:
                memory_context = raw_context
                if verbose:
                    print(f"[MEMORY] Using context (overlap: {relevant_overlap})")
            elif verbose:
                print("[MEMORY] Skipping irrelevant context")
    
    # ------------------------------------------------------------------
    # Retrieval with adaptive escalation.
    #
    # Non-adaptive (pinned) modes run a single retrieval honoring the flags,
    # with the legacy CRAG web fallback. Adaptive mode (the default set by
    # query.sh) starts cheap and escalates only while retrieval confidence
    # stays below ESCALATE_CONFIDENCE_MIN, keeping the best result at each step:
    #   tier 0: rag  ->  tier 1: +multi-pass  ->  tier 2: +web  ->  tier 3: full
    # ------------------------------------------------------------------
    adaptive = config["adaptive_enabled"]
    esc = config["escalate_threshold"]
    max_tier = config["max_tier"]
    web_results = []

    if not adaptive:
        # Single pass honoring the flags exactly (legacy behaviour).
        if verbose:
            print("[RETRIEVAL] Searching...")
        chunks = _retrieve(query, config, verbose)
        if not chunks:
            print("No relevant documents found.")
            return
        if rag_only:
            _print_rag_only(chunks, config)
            return
        retrieval_confidence = compute_retrieval_confidence(chunks)
        if verbose:
            print(f"[QUALITY] Initial confidence: {retrieval_confidence:.2f}")

        # Legacy CRAG web fallback
        if config["crag_enabled"] and not config["web_search_enabled"] and verbose:
            print("[CRAG] Enabled but WEB_SEARCH_ENABLED=false; skipping web fallback")
        if config["crag_enabled"] and config["web_search_enabled"]:
            crag_threshold = config.get("crag_threshold", 0.4)
            if retrieval_confidence < crag_threshold:
                if verbose:
                    print(f"[CRAG] Low confidence ({retrieval_confidence:.2f} < {crag_threshold}), triggering web search...")
                web_results = _web_search(query, verbose)
                if web_results:
                    chunks = _add_web_chunks(chunks, web_results)
                    retrieval_confidence = min(1.0, compute_retrieval_confidence(chunks) + 0.15)
                    if verbose:
                        print(f"[QUALITY] Confidence after web boost: {retrieval_confidence:.2f}")
            elif verbose:
                print(f"[CRAG] Confidence sufficient ({retrieval_confidence:.2f} >= {crag_threshold}), skipping web search")
    else:
        # Tier 0: plain RAG
        base_cfg = {**config, "multipass_enabled": False, "hyde_enabled": False, "rerank_enabled": False}
        chunks = _retrieve(query, base_cfg, verbose)
        if not chunks:
            print("No relevant documents found.")
            return
        if rag_only:
            _print_rag_only(chunks, config)
            return
        retrieval_confidence = _gate_score(query, chunks, config)
        tier_used = "rag"
        print(f"[ADAPTIVE] Tier 0 (rag): score {retrieval_confidence:.2f}")

        # Tier 1: multi-pass retrieval, plus a pseudo-relevance-feedback pass
        # that grounds a query rewrite in tier 0's own top chunk (recovers
        # corpus identifiers - addresses, unit codes - blind HyDE can't guess).
        if retrieval_confidence < esc and max_tier >= 1:
            print("[ADAPTIVE] Escalating -> tier 1 (multi-pass)")
            tier_coverage = compute_entity_coverage(query, chunks)
            mp_cfg = {**config, "multipass_enabled": True, "rerank_enabled": True, "hyde_enabled": False}
            mp_chunks = _retrieve(query, mp_cfg, verbose)

            top_chunk_text = chunks[0].get("text", "") if chunks and isinstance(chunks[0], dict) else ""
            prf_query = pseudo_relevance_expand(query, top_chunk_text)
            if prf_query != query:
                if verbose:
                    print(f"[PRF] Expanded query: {prf_query[:100]}...")
                prf_chunks = _search(prf_query, config["top_k"], None, config)
                seen_ids = {c.get("id") for c in mp_chunks if isinstance(c, dict)}
                for c in prf_chunks:
                    if not isinstance(c, dict) or c.get("id") not in seen_ids:
                        mp_chunks.append(c)
                        seen_ids.add(c.get("id") if isinstance(c, dict) else None)

            mp_conf = _gate_score(query, mp_chunks, config) if mp_chunks else -1
            # Keep the earlier tier on a tie: only a strict gain replaces it.
            mp_improved = mp_conf > retrieval_confidence
            if mp_improved:
                chunks, retrieval_confidence, tier_used = mp_chunks, mp_conf, "rag+multipass"
            print(f"[ADAPTIVE] Tier 1 (multi-pass): score {retrieval_confidence:.2f}")
            # Stop escalating when this tier gave no gain and did not add a
            # query entity: web and full will not add much.
            if _should_stop_escalation(query, chunks, mp_improved, previous_coverage=tier_coverage):
                print("[ADAPTIVE] No gain and no new query entity; stop escalation")
                max_tier = min(max_tier, 1)

        # Tier 2: web fallback (keep-best: web noise must never degrade the answer)
        if retrieval_confidence < esc and max_tier >= 2 and config["web_search_enabled"]:
            print("[ADAPTIVE] Escalating -> tier 2 (web search)")
            tier_coverage = compute_entity_coverage(query, chunks)
            web_improved = False
            web_results = _web_search(query, verbose)
            if web_results:
                cand = _add_web_chunks(chunks, web_results)
                cand_conf = _gate_score(query, cand, config)
                if cand_conf > retrieval_confidence:
                    chunks, retrieval_confidence, tier_used = cand, cand_conf, tier_used + "+web"
                    web_improved = True
            print(f"[ADAPTIVE] Tier 2 (web): score {retrieval_confidence:.2f}")
            if _should_stop_escalation(query, chunks, web_improved, previous_coverage=tier_coverage):
                print("[ADAPTIVE] No gain and no new query entity; stop escalation")
                max_tier = min(max_tier, 2)

        # Tier 3: full retrieval (multi-pass + HyDE + rerank), keep-best.
        # Web chunks, if they helped, are already preserved in `chunks` above.
        if retrieval_confidence < esc and max_tier >= 3:
            print("[ADAPTIVE] Escalating -> tier 3 (full)")
            full_cfg = {**config, "multipass_enabled": True, "hyde_enabled": True, "rerank_enabled": True}
            full_chunks = _retrieve(query, full_cfg, verbose)
            full_conf = _gate_score(query, full_chunks, config) if full_chunks else -1
            # Keep the earlier tier on a tie: a strict improvement is needed
            # to replace chunks that already passed the gate.
            if full_conf > retrieval_confidence:
                chunks, retrieval_confidence, tier_used = full_chunks, full_conf, "full"
            print(f"[ADAPTIVE] Tier 3 (full): score {retrieval_confidence:.2f}")

        print(f"[ADAPTIVE] Answer tier: {tier_used} (score {retrieval_confidence:.2f})")
        chunks = _drop_weak_tail(chunks)
    
    # Abstention check. Adaptive mode gates on the reranker score, so it uses the
    # low abstention_floor (answer whenever a minimally relevant chunk exists);
    # pinned modes keep the legacy heuristic threshold.
    abstain_min = config["abstention_floor"] if adaptive else config["confidence_threshold"]
    if config["abstention_enabled"] and retrieval_confidence < abstain_min:
        if verbose:
            print(f"[QUALITY] Low relevance ({retrieval_confidence:.2f} < {abstain_min}), abstaining")
        
        # Log to ledger
        if config["quality_ledger_enabled"]:
            ledger = QualityLedger()
            ledger.log_entry(
                query=query,
                retrieval_score=retrieval_confidence,
                coverage_score=0,
                grounding_score=0,
                abstained=True,
                feedback=feedback if feedback else None,
            )
        
        print(config["abstention_message"])
        return
    
    # Generate answer
    if verbose:
        print("[GENERATE] Generating answer...")
    
    # Stage timings: retrieval (search + gate) vs generation phase.
    t_generation_start = time.time()
    gen_cfg = {
        "max_context_chars": config["max_context_chars"],
        "num_predict": config["num_predict"],
        "citations": config["citations_enabled"],
    }
    answer = generate_answer(query, chunks, memory_context, gen_cfg)
    
    if not answer:
        print("Failed to generate answer.")
        return
    
    # adaptive: the gate score only measures topical relevance, so a chunk
    # about the right entity but missing the specific fact still passes the
    # gate. Force one escalation to the full tier when the answer itself
    # says nothing was found and we haven't already tried the top tier -
    # this catches failures the gate score can't see.
    if adaptive and is_non_answer(answer) and tier_used != "full" and max_tier >= 3:
        if verbose:
            print("[ADAPTIVE] Answer indicates no information found; forcing escalation to tier 3 (full)")
        # PRF: ground the retrieval in the current top chunk's own text rather
        # than a blind HyDE guess, which can hallucinate identifiers (wrong
        # names/addresses) the LLM has never actually seen in the corpus.
        top_chunk_text = chunks[0].get("text", "") if chunks and isinstance(chunks[0], dict) else ""
        prf_query = pseudo_relevance_expand(query, top_chunk_text)
        full_cfg = {**config, "multipass_enabled": True, "hyde_enabled": True, "rerank_enabled": True}
        full_chunks = _retrieve(query, full_cfg, verbose)
        if prf_query != query:
            if verbose:
                print(f"[PRF] Expanded query: {prf_query[:100]}...")
            prf_chunks = _search(prf_query, config["top_k"], None, config)
            seen_ids = {c.get("id") for c in full_chunks if isinstance(c, dict)}
            for c in prf_chunks:
                if not isinstance(c, dict) or c.get("id") not in seen_ids:
                    full_chunks.append(c)
                    seen_ids.add(c.get("id") if isinstance(c, dict) else None)
        if full_chunks:
            full_conf = _gate_score(query, full_chunks, config)
            full_chunks = _drop_weak_tail(full_chunks)
            full_answer = generate_answer(query, full_chunks, memory_context, gen_cfg)
            if full_answer and not is_non_answer(full_answer):
                chunks, retrieval_confidence, tier_used, answer = (
                    full_chunks, full_conf, tier_used + "+forced-full", full_answer)
                print(f"[ADAPTIVE] Forced full retrieval recovered an answer (score {full_conf:.2f})")
            elif verbose:
                print("[ADAPTIVE] Forced full retrieval did not recover an answer")


    # reflection: LLM-tier escalation. Separate axis from the retrieval
    # cascade above - if the answer's groundedness is uncertain, regenerate
    # with the next LLM tier up (quick -> default -> deep) rather than
    # retrying the same model, which is how the multipass/full escalation
    # above already handles retrieval quality. Only runs for high-stakes
    # queries (or REFLECTION_ALWAYS=true) to keep the extra verification
    # call's cost near zero for everyday queries.
    if config["tier_escalation_enabled"]:
        from reflection import verify_answer, should_verify
        if should_verify(query):
            context_text = "\n\n".join(
                c.get("text", "") for c in chunks if isinstance(c, dict)
            )
            retries = 0
            max_retries = config["tier_escalation_max_retries"]
            conf_threshold = config["tier_escalation_confidence_threshold"]
            tier_idx = _TIER_LADDER.index(_current_llm_tier())
            while tier_idx < len(_TIER_LADDER) - 1 and retries < max_retries:
                verdict = verify_answer(query, answer, context_text)
                if verbose:
                    print(f"[REFLECTION] grounded={verdict['grounded']} "
                          f"confidence={verdict['confidence']:.2f}")
                if verdict["grounded"] and verdict["confidence"] >= conf_threshold:
                    break
                tier_idx += 1
                next_tier = _TIER_LADDER[tier_idx]
                if verbose:
                    print(f"[REFLECTION] Escalating LLM tier to '{next_tier}' "
                          f"and regenerating")
                os.environ["QUERY_MODE_ACTIVE"] = next_tier
                new_answer = generate_answer(query, chunks, memory_context, gen_cfg)
                if new_answer:
                    answer = new_answer
                retries += 1

    t_generation = time.time() - t_generation_start
    t_retrieval = t_generation_start - start_time

    # Grounding check
    grounding_score = 1.0
    if config["grounding_check_enabled"]:
        grounding_score, ungrounded = verify_grounding(answer, chunks, config["grounding_threshold"])
        if verbose:
            print(f"[GROUNDING] Score: {grounding_score:.2f}")
    
    # Coverage score
    coverage_score = compute_answer_coverage(query, answer, chunks)
    
    # Log to quality ledger
    if config["quality_ledger_enabled"]:
        ledger = QualityLedger()
        ledger.log_entry(
            query=query,
            retrieval_score=retrieval_confidence,
            coverage_score=coverage_score,
            grounding_score=grounding_score,
            abstained=False,
            feedback=feedback if feedback else None,
            metadata={
                "chunks": len(chunks),
                "web_results": len(web_results),
                "hyde": config["hyde_enabled"],
                "rerank": config["rerank_enabled"],
                "hybrid_mode": get_hybrid_mode(),
            }
        )
    
    # Update memory
    if memory:
        memory.add_turn(query, answer)
    
    # Cache result
    if cache and not no_cache:
        cache.set(query, answer, config_hash)
    
    # Output
    elapsed = time.time() - start_time
    
    if debug or os.environ.get("RAH_TIMINGS", "false").lower() == "true":
        print(f"[TIMING] retrieval {t_retrieval:.1f}s | generation {t_generation:.1f}s | total {elapsed:.1f}s", file=sys.stderr)
    
    if debug:
        debug_info = get_debug_info()
        print("\n=== Debug Info ===")
        print(f"LLM: {debug_info['llm_model']} ({debug_info['llm_calls']} calls, {debug_info['llm_total_time']:.1f}s)")
        print(f"Embedding: {debug_info['embedding_model']} ({debug_info['embedding_calls']} calls)")
        print(f"Hybrid: {get_hybrid_mode()}")
        print(f"Retrieval confidence: {retrieval_confidence:.2f}")
        print(f"Coverage score: {coverage_score:.2f}")
        print(f"Grounding score: {grounding_score:.2f}")
        print(f"Total time: {elapsed:.1f}s")
        print("\n=== Sources ===")
        for i, chunk in enumerate(chunks[:5], 1):
            filename = chunk.get("filename", "unknown")
            score = chunk.get("rrf_score", 0) or chunk.get("rerank_score", 0)
            sparse = chunk.get("sparse_model", "")
            chunk_type = chunk.get("chunk_type", "")
            if chunk_type == "web":
                source_url = chunk.get("source", "")[:60]
                print(f"  [{i}] WEB: {source_url}")
            else:
                sparse_tag = f" [sparse]" if sparse else ""
                details = []
                if chunk.get("content_hash"):
                    details.append(f"v={str(chunk.get('content_hash'))[:8]}")
                if chunk.get("page_number") is not None:
                    details.append(f"p.{chunk.get('page_number')}")
                section = chunk.get("section_path") or chunk.get("section")
                if section:
                    details.append(str(section))
                if chunk.get("chunk_index") is not None:
                    details.append(f"chunk {chunk.get('chunk_index')}")
                meta_tag = f" [{', '.join(details)}]" if details else ""
                print(f"  [{i}] {filename} (score: {score:.3f}){sparse_tag}{meta_tag}")
        print("\n=== Answer ===")
    
    print(answer)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python query_main.py 'your question'")
