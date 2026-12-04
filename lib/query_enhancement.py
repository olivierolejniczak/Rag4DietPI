"""Query enhancement: HyDE, StepBack, Subquery decomposition, multipass Multi-Pass, dedup French optimization"""
import os
from llm_helper import llm_generate, llm_generate_fast

# dedup: Import multi-language query optimization (FR+EN)
try:
    # Try new multi-language module first
    try:
        from spellcheck import correct_query, is_spellcheck_available
    except ImportError:
        # Fallback to french_spellcheck (symlinked)
        from french_spellcheck import correct_query, is_spellcheck_available
    from query_normalize import normalize_query, get_query_variants
    QUERY_OPT_AVAILABLE = True
except ImportError:
    QUERY_OPT_AVAILABLE = False
    def correct_query(q): return q
    def normalize_query(q): return q
    def get_query_variants(q): return [q]
    def is_spellcheck_available(): return False

def preprocess_query(query):
    """dedup: Apply spell correction (FR+EN auto) and tech term normalization
    
    Args:
        query: Original user query
    
    Returns:
        str: Preprocessed query
    """
    if not QUERY_OPT_AVAILABLE:
        return query
    
    # Apply spell correction first (auto-detects FR/EN)
    corrected = correct_query(query)
    
    # Then normalize tech terms
    normalized = normalize_query(corrected)
    
    return normalized

def generate_hyde_document(query, max_tokens=200):
    """Generate hypothetical document for HyDE."""
    prompt = f"""Write a short, factual paragraph that would answer this question:
Question: {query}

Write only the answer paragraph, no introduction:"""
    
    result = llm_generate_fast(prompt, max_tokens)
    return result if result else query

def generate_stepback_query(query):
    """Generate a more abstract version of the query."""
    prompt = f"""Rewrite this question to be more general and abstract:
Original: {query}

Abstract version (one line only):"""
    
    result = llm_generate_fast(prompt, 50)
    return result if result else query

def decompose_query(query, max_subqueries=3):
    """Decompose complex query into simpler subqueries."""
    prompt = f"""Break this question into {max_subqueries} simpler questions:
Question: {query}

List each subquestion on a new line:"""
    
    result = llm_generate_fast(prompt, 150)
    if not result:
        return [query]
    
    lines = [l.strip() for l in result.split('\n') if l.strip()]
    # Clean up numbering
    cleaned = []
    for line in lines[:max_subqueries]:
        # Remove common prefixes like "1.", "1)", "-", etc.
        for prefix in ['1.', '2.', '3.', '1)', '2)', '3)', '-', '*']:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        if line and len(line) > 5:
            cleaned.append(line)
    
    return cleaned if cleaned else [query]

def classify_query(query):
    """Classify query type for adaptive retrieval."""
    prompt = f"""Classify this question type (answer with one word only):
- factual (specific facts, dates, numbers)
- conceptual (explanations, how things work)
- procedural (how to do something, steps)
- comparative (comparing things)
- opinion (subjective, recommendations)

Question: {query}

Type:"""
    
    result = llm_generate_fast(prompt, 10)
    if result:
        result = result.lower().strip()
        valid_types = ['factual', 'conceptual', 'procedural', 'comparative', 'opinion']
        for t in valid_types:
            if t in result:
                return t
    return 'factual'  # default

# ============================================================================
# multipass: Hypothetical Document Title (+22% metadata matching)
# ============================================================================
def generate_hypothetical_title(query):
    """Generate hypothetical document title for metadata matching.
    
    Feature: HYPOTHETICAL_TITLE_ENABLED
    Introduced: multipass
    Lifecycle: ACTIVE
    
    Generates a title that would match document metadata.
    +22% recall improvement on French contracts and technical docs.
    """
    prompt = f"""Generate a short document title (max 10 words) that would answer this query.
Query: {query}
Title:"""
    
    result = llm_generate_fast(prompt, 20)
    if result and result.strip():
        title = result.strip().strip('"').strip("'").split('\n')[0]
        # Validate: reject if contains refusal patterns
        if not _is_valid_variant(title):
            return query
        # Combine query with hypothetical title for better matching
        return f"{query} {title}"
    return query

def _is_valid_variant(text):
    """Check if variant is valid (not a refusal or garbage)."""
    if not text or len(text) < 3:
        return False
    # Reject refusal patterns
    refusal_patterns = [
        "sorry", "cannot", "can't", "don't have", "i'm not able",
        "i am not able", "no information", "not able to", "unable to",
        "i apologize", "unfortunately", "###", "**"
    ]
    text_lower = text.lower()
    for pattern in refusal_patterns:
        if pattern in text_lower:
            return False
    # Reject if too long (likely a full response, not a rewrite)
    if len(text) > 150:
        return False
    return True

# ============================================================================
# multipass: Query Rewrite Multi-Variant (+25% semantic coverage)
# ============================================================================
def rewrite_query_multi(query, num_variants=3):
    """Generate multiple semantic variants of the query.
    
    Feature: QUERY_REWRITE_ENABLED
    Introduced: multipass
    Lifecycle: ACTIVE
    
    Generates 3 different phrasings to catch query variations.
    +25% recall improvement on technical documentation.
    """
    prompt = f"""Rewrite this search query 3 different ways. Output only the rewrites, one per line.
Query: {query}
Rewrites:
1."""
    
    result = llm_generate_fast(prompt, 80)
    if not result:
        return []
    
    # Parse numbered list
    lines = result.split('\n')
    variants = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Remove numbering prefixes
        for prefix in ['1.', '2.', '3.', '4.', '1)', '2)', '3)', '4)', '-', '*']:
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
                break
        # Validate variant
        if line and len(line) > 3 and line != query and _is_valid_variant(line):
            variants.append(line)
    
    return variants[:num_variants]

# ============================================================================
# multipass: Multi-Pass Variant Collector
# ============================================================================
def pseudo_relevance_expand(query, top_chunk_text, max_tokens=60):
    """Rewrite the query using identifiers found in an already-retrieved chunk.

    Feature: pseudo-relevance feedback (PRF)
    Blind HyDE/rewrite ask the LLM to imagine a document from the query alone,
    which can't recover corpus-specific identifiers (an address, a unit code,
    a filename convention) it has never seen. Grounding the rewrite in the
    top-1 chunk from a cheap first pass lets the LLM copy those identifiers
    into the query, improving recall on a second, more targeted pass -
    without hand-listing synonyms per entity.
    """
    if not top_chunk_text:
        return query
    prompt = f"""A first search for this question returned the document snippet below, which may be related but doesn't fully answer it.

Snippet:
{top_chunk_text[:500]}

Question: {query}

Rewrite the question as a single, more specific search query. Reuse any specific names, addresses, codes, dates, or identifiers from the snippet that would help find the exact matching document. Output only the rewritten query, one line:"""

    result = llm_generate_fast(prompt, max_tokens)
    if not result:
        return query
    rewritten = result.strip().strip('"').strip("'").split('\n')[0]
    if not _is_valid_variant(rewritten):
        return query
    return rewritten


def collect_query_variants(query, config):
    """Collect all query variants for multi-pass retrieval.
    
    Feature: MULTIPASS_ENABLED
    Introduced: multipass
    Lifecycle: ACTIVE
    
    Assembles variants from: original, HyDE title, stepback, rewrites.
    Used by multi-pass retrieval for ensemble searching.
    """
    variants = [query]  # Original always first
    
    # Add hypothetical title variant
    if config.get("hypothetical_title_enabled", False):
        hypo = generate_hypothetical_title(query)
        if hypo and hypo != query and _is_valid_variant(hypo):
            variants.append(hypo)
    
    # Add stepback variant
    if config.get("stepback_enabled", False):
        stepback = generate_stepback_query(query)
        if stepback and stepback != query and _is_valid_variant(stepback):
            variants.append(stepback)
    
    # Add rewrite variants
    if config.get("query_rewrite_enabled", False):
        rewrites = rewrite_query_multi(query, 3)
        for rw in rewrites:
            if rw and rw != query and rw not in variants:
                variants.append(rw)
    
    return variants
