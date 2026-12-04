"""Quality Ledger for tracking retrieval and answer quality (quality+)"""
import os
import sqlite3
import json
import time
from datetime import datetime

class QualityLedger:
    def __init__(self, db_path=None):
        if db_path is None:
            db_path = os.environ.get("QUALITY_LEDGER_FILE", "cache/quality_ledger.sqlite")
        self.db_path = db_path
        self._init_db()
    
    def _init_db(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quality_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                query TEXT,
                query_hash TEXT,
                retrieval_score REAL,
                coverage_score REAL,
                grounding_score REAL,
                final_score REAL,
                abstained INTEGER,
                feedback TEXT,
                metadata TEXT
            )
        """)
        conn.commit()
        conn.close()
    
    def log_entry(self, query, retrieval_score, coverage_score, grounding_score, 
                  abstained=False, feedback=None, metadata=None):
        import hashlib
        query_hash = hashlib.md5(query.encode()).hexdigest()[:12]
        final_score = (retrieval_score + coverage_score + grounding_score) / 3
        
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO quality_entries 
            (timestamp, query, query_hash, retrieval_score, coverage_score, 
             grounding_score, final_score, abstained, feedback, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(),
            query,
            query_hash,
            retrieval_score,
            coverage_score,
            grounding_score,
            final_score,
            1 if abstained else 0,
            feedback,
            json.dumps(metadata) if metadata else None
        ))
        conn.commit()
        conn.close()
        
        return final_score
    
    def get_stats(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM quality_entries")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT AVG(final_score) FROM quality_entries")
        avg_score = cursor.fetchone()[0] or 0
        
        cursor.execute("SELECT SUM(abstained) FROM quality_entries")
        abstentions = cursor.fetchone()[0] or 0
        
        cursor.execute("SELECT COUNT(*) FROM quality_entries WHERE feedback IS NOT NULL")
        with_feedback = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            "total_queries": total,
            "average_score": round(avg_score, 3),
            "abstention_rate": round(abstentions / max(total, 1), 3),
            "feedback_count": with_feedback,
        }
    
    def get_recent(self, limit=10):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT timestamp, query, final_score, abstained, feedback
            FROM quality_entries
            ORDER BY id DESC LIMIT ?
        """, (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "timestamp": r[0],
                "query": r[1],
                "score": r[2],
                "abstained": bool(r[3]),
                "feedback": r[4],
            }
            for r in rows
        ]

def compute_retrieval_confidence(chunks):
    """Compute confidence score for retrieved chunks."""
    if not chunks:
        return 0.0
    
    scores = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            # RRF scores are small (0.01-0.1), cosine scores are 0-1
            score = chunk.get("rerank_score") or chunk.get("rrf_score") or 0
            scores.append(float(score))
    
    if not scores:
        return 0.0
    
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    
    # Detect score type by max value:
    # - RRF with k=1: max=0.5 (rank 1), typical avg 0.2-0.4
    # - RRF with k=60: max~0.016, typical avg 0.01-0.02  
    # - Cosine/rerank: max 0.7-1.0, typical avg 0.5-0.9
    
    if max_score <= 0.02:
        # Small RRF scores (k=60): scale up significantly
        normalized = min(1.0, avg_score * 50)
    elif max_score <= 0.55:
        # Standard RRF scores (k=1): top rank = 0.5
        # avg of 0.29 (5 results) should map to ~0.7 confidence
        normalized = min(1.0, avg_score * 2.5)
    else:
        # Cosine or rerank scores already in good range
        normalized = min(1.0, avg_score)
    
    return normalized

def compute_answer_coverage(query, answer, chunks):
    """Compute how well the answer covers the query using chunk content."""
    if not answer or not chunks:
        return 0.0
    
    query_words = set(query.lower().split())
    answer_words = set(answer.lower().split())
    
    chunk_words = set()
    for chunk in chunks:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        chunk_words.update(text.lower().split())
    
    # How many query words appear in answer
    query_coverage = len(query_words & answer_words) / max(len(query_words), 1)
    
    # How many answer words come from chunks
    grounding = len(answer_words & chunk_words) / max(len(answer_words), 1)
    
    return (query_coverage + grounding) / 2

# adaptive: generic entity-coverage check for the escalation gate.
#
# The cross-encoder gate score (see query_main._gate_score) rates topical
# relevance, but can score a chunk highly on generic phrasing overlap while
# missing the specific entity the query names (a property address, a unit
# code, a person). Rather than hand-listing synonyms per entity, extract the
# query's own identifying tokens - capitalized words and digit sequences -
# and check they actually occur in the retrieved text. This generalizes to
# any query with a proper noun or code, not just ones we've seen fail before.
import re

_STOPWORDS_INITIAL_CAPS = {
    "quel", "quelle", "quels", "quelles", "qui", "que", "quoi", "comment",
    "pourquoi", "combien", "ou", "quand", "est", "sont", "le", "la", "les",
    "un", "une", "des", "what", "who", "when", "where", "why", "how", "which",
}

def extract_entity_tokens(query):
    """Return the set of proper-noun/number tokens that identify *this* query.

    Skips the first word (sentence-initial capital is not informative) and
    common interrogative/article words that get capitalized by mistake.
    """
    words = query.strip().split()
    tokens = set()
    for i, w in enumerate(words):
        cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", w)
        if not cleaned:
            continue
        if i == 0 and cleaned[:1].isupper():
            continue
        if cleaned.lower() in _STOPWORDS_INITIAL_CAPS:
            continue
        if re.search(r"\d", cleaned):
            tokens.add(cleaned.lower())
        elif cleaned[:1].isupper() and len(cleaned) >= 3:
            tokens.add(cleaned.lower())
    return tokens

def compute_entity_coverage(query, chunks, top_n=3):
    """Fraction of the query's identifying tokens found in the top chunks.

    Returns 1.0 (no penalty) when the query has no identifying tokens to
    check, since there's nothing entity-specific to verify.
    """
    entities = extract_entity_tokens(query)
    if not entities:
        return 1.0
    text = " ".join(
        (c.get("text", "") if isinstance(c, dict) else str(c))
        for c in chunks[:top_n]
    ).lower()
    found = sum(1 for e in entities if e in text)
    return found / len(entities)
