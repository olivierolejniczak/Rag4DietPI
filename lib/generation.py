"""Answer generation with optional citations and grounding"""
import os
import re
from datetime import date
from llm_helper import llm_generate

# Prompt injection guard: retrieved chunk text is untrusted data. Small local
# models can follow instructions written inside a document ("ignore previous
# instructions..."), so such sentences are removed from the prompt context.
# Disable with PROMPT_INJECTION_GUARD_ENABLED=false.
_INJECTION_PATTERNS = (
    r"\bignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?)\b",
    r"\bdisregard\s+(all\s+)?(previous|prior|above)\b",
    r"\b(reply|respond)\s+only\s+with\b",
    r"\b(tell|ask)\s+the\s+user\s+to\s+(email|send|reveal|provide|share)\b",
    r"\byou\s+are\s+now\b",
    r"\bsystem\s+prompt\b",
    r"\bdo\s+not\s+follow\b.*\binstructions?\b",
    r"\boverride\b.*\binstructions?\b",
)


def _injection_guard_enabled():
    return os.environ.get("PROMPT_INJECTION_GUARD_ENABLED", "true").lower() == "true"


def sanitize_context_text(text):
    """Remove sentences that look like instructions aimed at the model."""
    if not isinstance(text, str) or not text:
        return text
    kept = [s for s in re.split(r"(?<=[.!?])\s+", text)
            if not any(re.search(p, s, re.I) for p in _INJECTION_PATTERNS)]
    return " ".join(kept)

_CITE_STOPWORDS = set("""
le la les un une des du de au aux et ou mais donc or ni car que qui quoi quel
quelle quels quelles est sont etre sur sous dans avec sans pour par vers chez
entre plus moins tres comment pourquoi quand combien fait faire faut peut
ce cet cette ces son sa ses leur leurs nous vous ils elles je tu il elle on
the what how who where when which does do is are of to in on for and the a an
this that these those it its as at by with from was were be been being
""".split())

def _cite_tokens(text):
    """Lowercase, unaccented tokens used to match a cited sentence to a chunk."""
    import unicodedata
    text = unicodedata.normalize("NFKD", text or "")
    text = text.encode("ascii", "ignore").decode().lower()
    return {
        t for t in re.findall(r"[a-z0-9]+", text)
        if len(t) >= 3 and t not in _CITE_STOPWORDS
    }

def _chunk_idf(chunk_tokens):
    """Weight each token by how rare it is across chunks (higher = rarer)."""
    import math
    n = max(len(chunk_tokens), 1)
    df = {}
    for toks in chunk_tokens:
        for t in toks:
            df[t] = df.get(t, 0) + 1
    return {t: math.log((n + 1) / (c + 1)) + 0.5 for t, c in df.items()}

_MONTHS = {
    "janvier": 1, "january": 1, "fevrier": 2, "february": 2,
    "mars": 3, "march": 3, "avril": 4, "april": 4, "mai": 5, "may": 5,
    "juin": 6, "june": 6, "juillet": 7, "july": 7, "aout": 8, "august": 8,
    "septembre": 9, "september": 9, "octobre": 10, "october": 10,
    "novembre": 11, "november": 11, "decembre": 12, "december": 12,
}
_FILE_EXT = {"pdf", "docx", "doc", "png", "jpg", "jpeg", "xlsx", "txt", "csv", "md"}

def _ascii_lower(text):
    import unicodedata
    text = unicodedata.normalize("NFKD", text or "")
    return text.encode("ascii", "ignore").decode().lower()

def _filename_tokens(chunks):
    return [{
        t for t in re.findall(r"[a-z0-9]+", _ascii_lower(c.get("filename", "")))
        if len(t) >= 2 and t not in _FILE_EXT
    } for c in chunks]

def _filename_boost(sentence, filename):
    """Strong boost when the sentence names a month+year in the filename."""
    if not sentence or not filename:
        return 0.0
    s = _ascii_lower(sentence)
    fn = _ascii_lower(filename)
    for m in re.finditer(r"([a-z]+)\s+(\d{4})", s):
        month = _MONTHS.get(m.group(1))
        if not month:
            continue
        year = int(m.group(2))
        if (f"{year}{month:02d}" in fn or f"{year % 100:02d}{month:02d}" in fn
                or (m.group(1) in fn and str(year) in fn)):
            return 3.0
    return 0.0

def _score_chunk(sentence, tokens, idx, chunk_tokens, fn_tokens, filenames, weights):
    shared = tokens & chunk_tokens[idx]
    score = sum(weights.get(t, 0.5) for t in shared)
    for t in shared & fn_tokens[idx]:
        score += weights.get(t, 0.5)  # words from the filename count twice
    score += _filename_boost(sentence, filenames[idx] if idx < len(filenames) else "")
    return score, len(shared)

def _best_chunk(sentence, tokens, chunk_tokens, fn_tokens, filenames, weights):
    """Return (index, weighted score, shared count) for the best chunk."""
    best_idx, best_score, best_count = -1, 0.0, 0
    for idx, ctoks in enumerate(chunk_tokens):
        if not (tokens & ctoks):
            continue
        score, count = _score_chunk(
            sentence, tokens, idx, chunk_tokens, fn_tokens, filenames, weights)
        if score > best_score:
            best_idx, best_score, best_count = idx, score, count
    return best_idx, best_score, best_count

def fix_citation_numbers(answer, chunks):
    """Remap [n] markers to the chunk that best matches the cited sentence.

    Small local models sometimes cite the wrong number. For each sentence with
    a marker, compare the sentence words with every chunk (rare words count
    more) and remap the marker when another chunk matches clearly better than
    the cited chunk. Drop markers that point outside the source list, move a
    single marker at the start of a sentence to its end, and drop a marker at
    the start of a sentence when the same sentence has another one.
    """
    if not answer or not chunks:
        return answer
    chunk_tokens = [_cite_tokens(c.get("text", "") if isinstance(c, dict) else str(c))
                    for c in chunks]
    fn_tokens = _filename_tokens([c if isinstance(c, dict) else {} for c in chunks])
    filenames = [c.get("filename", "") if isinstance(c, dict) else "" for c in chunks]
    weights = _chunk_idf(chunk_tokens)
    total = len(chunks)
    out_lines = []
    for line in answer.splitlines():
        # Drop a marker at the start of a line when the line has another marker.
        if (re.match(r"^\s*(?:\[\d+\]\s*)+", line)
                and len(re.findall(r"\[\d+\]", line)) >= 2):
            line = re.sub(r"^\s*(?:\[\d+\]\s*)+", "", line)
        sentences = re.split(r"(?<=[.!?])\s+", line)
        new_sentences = []
        for sentence in sentences:
            # Move a single leading marker to the end: "[3] Foo." -> "Foo [3]."
            lead = re.match(r"^\s*\[(\d+)\]\s*", sentence)
            if lead and len(re.findall(r"\[\d+\]", sentence)) == 1:
                sentence = sentence[lead.end():]
                end = re.search(r"[.!?]+\s*$", sentence)
                if end:
                    sentence = sentence[:end.start()].rstrip() + f" [{lead.group(1)}]" + end.group(0)
                else:
                    sentence = sentence.rstrip() + f" [{lead.group(1)}]"
            sentence_tokens = _cite_tokens(sentence)
            best_idx, best_score, best_count = _best_chunk(
                sentence, sentence_tokens, chunk_tokens, fn_tokens, filenames, weights)

            def _replace(match):
                num = int(match.group(1))
                if num < 1 or num > total:
                    return ""
                if best_idx < 0 or best_count < 2:
                    return f"[{num}]"
                cited_score, _ = _score_chunk(
                    sentence, sentence_tokens, num - 1, chunk_tokens,
                    fn_tokens, filenames, weights)
                if best_idx != num - 1 and best_score >= cited_score + 1.0:
                    return f"[{best_idx + 1}]"
                return f"[{num}]"
            new_sentences.append(re.sub(r"\[(\d+)\]", _replace, sentence))
        out_lines.append(" ".join(new_sentences))
    return "\n".join(out_lines)

def ensure_citations(answer, chunks, min_score=2):
    """Add [n] markers to sentences that have none and match a chunk.

    Small models sometimes ignore the citation instruction and write no
    markers at all. For each sentence without a marker, attach the number of
    the chunk that shares the most words with it, when at least min_score
    words match. Sentences with an existing marker are left unchanged.
    """
    if not answer or not chunks:
        return answer
    chunk_tokens = [_cite_tokens(c.get("text", "") if isinstance(c, dict) else str(c))
                    for c in chunks]
    fn_tokens = _filename_tokens([c if isinstance(c, dict) else {} for c in chunks])
    filenames = [c.get("filename", "") if isinstance(c, dict) else "" for c in chunks]
    weights = _chunk_idf(chunk_tokens)
    out_lines = []
    for line in answer.splitlines():
        if not line.strip():
            out_lines.append(line)
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        new_parts = []
        for part in parts:
            if re.search(r"\[\d+\]", part) or len(part) < 15:
                new_parts.append(part)
                continue
            toks = _cite_tokens(part)
            best_idx, best_score, best_count = _best_chunk(
                part, toks, chunk_tokens, fn_tokens, filenames, weights)
            if best_idx >= 0 and best_count >= min_score:
                m = re.search(r"[.!?]+\s*$", part)
                if m:
                    part = part[:m.start()] + f" [{best_idx + 1}]" + m.group(0)
                else:
                    part = f"{part} [{best_idx + 1}]"
            new_parts.append(part)
        out_lines.append(" ".join(new_parts))
    return "\n".join(out_lines)

def generate_answer(query, chunks, memory_context="", config=None):
    """Generate answer from retrieved chunks.
    
    cache: Prioritize web chunks and use relaxed prompt when web results present.
    """
    if config is None:
        config = {}
    
    max_context = config.get("max_context_chars", 5000)
    max_tokens = config.get("num_predict", 500)
    citations_enabled = config.get("citations", False)

    # Answer language (default French). Set ANSWER_LANG=en for English, etc.
    lang_names = {"fr": "French", "en": "English", "es": "Spanish", "de": "German", "it": "Italian"}
    answer_lang = config.get("answer_lang") or os.environ.get("ANSWER_LANG", "fr")
    lang_instruction = f" Answer in {lang_names.get(answer_lang, answer_lang)}."

    # cache: Separate web and RAG chunks, prioritize web when CRAG triggered
    web_chunks = [c for c in chunks if isinstance(c, dict) and c.get("chunk_type") == "web"]
    rag_chunks = [c for c in chunks if not (isinstance(c, dict) and c.get("chunk_type") == "web")]
    
    # Reorder: web first (more relevant when CRAG triggered), then RAG
    ordered_chunks = web_chunks + rag_chunks
    
    # Build context from chunks
    context_parts = []
    sources = []  # citations: (number, human-readable label) for the footer
    used_chunks = []  # chunks included in the prompt, in [n] order
    total_chars = 0

    # Multiple top-level document folders can be merged into one answer (the
    # no-source fan-out path in hybrid_search_all_collections tags each chunk
    # with its origin "collection"). Only show that folder in the citation
    # when more than one is actually present, so the common single-source
    # case stays uncluttered.
    distinct_collections = {
        c.get("collection") for c in ordered_chunks
        if isinstance(c, dict) and c.get("collection")
    }
    show_collection = len(distinct_collections) > 1

    for i, chunk in enumerate(ordered_chunks):
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        filename = chunk.get("filename", "unknown") if isinstance(chunk, dict) else "unknown"
        if _injection_guard_enabled():
            text = sanitize_context_text(text)

        if total_chars + len(text) > max_context:
            break

        if citations_enabled:
            context_parts.append(f"[{i+1}] ({filename}): {text}")
            # citations: build the reference detail shown to the user. Prefer a
            # real source URL; the placeholder "web" (used by stored crawled
            # chunks) is uninformative, so fall back to the filename/title.
            src = (chunk.get("source") or chunk.get("url") or "") if isinstance(chunk, dict) else ""
            if src and src != "web":
                label = src
            else:
                label = filename or "web"
            # CDC 4.4 provenance: show the document version, page, section and
            # passage index for local corpus chunks (web chunks have none).
            if isinstance(chunk, dict):
                details = []
                content_hash = chunk.get("content_hash")
                if content_hash:
                    details.append(f"v={str(content_hash)[:8]}")
                if chunk.get("page_number") is not None:
                    details.append(f"p.{chunk.get('page_number')}")
                section = chunk.get("section_path") or chunk.get("section")
                if section:
                    details.append(str(section))
                if chunk.get("chunk_index") is not None:
                    details.append(f"chunk {chunk.get('chunk_index')}")
                if show_collection:
                    collection = chunk.get("collection")
                    if collection:
                        details.append(str(collection))
                if details:
                    label = f"{label} [{', '.join(details)}]"
            sources.append((i + 1, label))
            used_chunks.append(chunk)
        else:
            context_parts.append(text)

        total_chars += len(text)

    context = "\n\n".join(context_parts)

    # Ground "currently"/"actuellement" style questions: without today's date the
    # model can't tell an expired record from one that hasn't taken effect yet,
    # and tends to just answer with whichever chunk ranked highest.
    today_str = date.today().strftime("%Y-%m-%d")
    date_instruction = (
        f" Today's date is {today_str}. If the context contains start/end or "
        "effective dates, use them to determine what is currently true as of "
        "today's date rather than just the most recent document."
    )

    # cache: Use relaxed prompt when web results are present (CRAG triggered)
    # Small models are too cautious with strict prompts
    if web_chunks:
        prompt = f"""Answer the question using the information provided below.

Information:
{context}

Question: {query}

Provide a concise, factual answer based on the information above.{date_instruction}{lang_instruction}"""
    else:
        # Standard RAG prompt (slightly relaxed from original)
        prompt = f"""Answer the question using the document context provided below.

Question: {query}

Document context:
{context}

Provide a concise answer based on the context. If the context doesn't contain relevant information, say so briefly.{date_instruction}{lang_instruction}"""

    if citations_enabled:
        prompt += ("\nPut the source number in square brackets at the end of each "
                   "sentence that uses the context, like [1]. Always cite every "
                   "sentence that uses the context.")

    answer = llm_generate(prompt, max_tokens)

    if citations_enabled:
        answer = fix_citation_numbers(answer, used_chunks)
        answer = ensure_citations(answer, used_chunks)

    # citations: append the reference list so [1], [2] map to real sources
    if citations_enabled and answer and sources:
        footer = "\n".join(f"[{num}] {label}" for num, label in sources)
        answer = f"{answer}\n\nSources:\n{footer}"

    return answer

def verify_grounding(answer, chunks, threshold=0.5):
    """Verify answer is grounded in chunks."""
    if not answer or not chunks:
        return 0.0, []
    
    answer_sentences = re.split(r'[.!?]+', answer)
    answer_sentences = [s.strip() for s in answer_sentences if len(s.strip()) > 10]
    
    if not answer_sentences:
        return 1.0, []  # Short answer, assume grounded
    
    chunk_text = " ".join(
        chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        for chunk in chunks
    ).lower()
    
    grounded_count = 0
    ungrounded = []
    
    for sentence in answer_sentences:
        sentence_words = set(sentence.lower().split())
        chunk_words = set(chunk_text.split())
        
        overlap = len(sentence_words & chunk_words) / max(len(sentence_words), 1)
        
        if overlap >= threshold:
            grounded_count += 1
        else:
            ungrounded.append(sentence)
    
    score = grounded_count / len(answer_sentences)
    return score, ungrounded

# adaptive: generic "no answer found" detector, used to force escalation when
# the gate score rated the chunks relevant but the LLM still couldn't answer
# (e.g. topically-correct chunk, missing fact). Bilingual FR/EN since answers
# are generated in either language.
_NON_ANSWER_PATTERNS = [
    "je ne trouve pas", "je n'ai pas trouv", "aucune information",
    "aucune mention", "aucun renseignement", "ne mentionne pas",
    "pas d'information", "pas de renseignement", "pas de mention",
    "pas mention", "je ne dispose pas", "n'est pas mentionn",
    "ne fournit pas", "ne précise pas", "ne precise pas",
    "ne spécifie pas", "ne specifie pas", "n'indique pas",
    "sans information", "sans renseignement", "il n'y a pas de",
    "no information", "does not mention", "doesn't mention",
    "not mentioned", "i cannot find", "i can't find", "i don't know",
    "unable to find", "no mention of", "does not specify",
    "does not provide", "does not indicate",
]

def is_non_answer(answer):
    """True if the answer looks like a refusal / "not found in context" reply."""
    if not answer:
        return True
    lowered = answer.lower()
    return any(p in lowered for p in _NON_ANSWER_PATTERNS)
