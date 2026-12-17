"""Document-level deduplication module

Feature: DOC_DEDUP_ENABLED
Introduced: dedup
Lifecycle: ACTIVE

Detects duplicate documents by hashing full extracted text content.
Skips entire documents that have identical content to previously ingested docs.
Saves ~90% storage on contract revisions with minor filename changes.

CDC 4.4 lifecycle: keeps every path of a duplicate document (paths list),
flags near-duplicates (word-set MinHash similarity) without removing them,
and allows removing an index entry when all its paths are gone.
"""

import os
import json
import hashlib
import re
import time

_doc_index = None
_doc_index_path = None

_MINHASH_HASHES = 16
_MAX_TOKENS_FOR_SKETCH = 400
_MAX_TOKENS_FOR_EXACT = 80
_DEFAULT_NEAR_DUP_THRESHOLD = 0.75


def _get_config():
    """Get doc dedup configuration"""
    return {
        "enabled": os.environ.get("DOC_DEDUP_ENABLED", "true").lower() == "true",
        "index_path": os.environ.get("DOC_DEDUP_INDEX", "cache/doc_dedup.json"),
    }


def _load_index():
    """Load document hash index from disk"""
    global _doc_index, _doc_index_path

    config = _get_config()
    path = config["index_path"]

    # Reload when the configured path changed (tests, alternate cache dirs)
    if _doc_index is not None and _doc_index_path == path:
        return _doc_index

    _doc_index_path = path

    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                _doc_index = json.load(f)
        except Exception:
            _doc_index = {}
    else:
        _doc_index = {}

    return _doc_index


def _save_index():
    """Save document hash index to disk"""
    global _doc_index, _doc_index_path

    if _doc_index is None or _doc_index_path is None:
        return

    dirname = os.path.dirname(_doc_index_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    try:
        with open(_doc_index_path, 'w') as f:
            json.dump(_doc_index, f, indent=2)
    except Exception:
        pass


def get_doc_content_hash(text):
    """Calculate MD5 hash of document text content

    Args:
        text: Extracted text content from document

    Returns:
        str: MD5 hash of normalized text
    """
    # Normalize text: lowercase, strip whitespace, collapse spaces
    normalized = ' '.join(text.lower().split())
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()


def minhash_signature(text, num_hashes=_MINHASH_HASHES):
    """Compact MinHash sketch of the document word set (CDC 4.4 near-duplicates).

    Near-duplicates (one extra line, different punctuation) share most words, so
    their sketches match in most positions. The sketch is fixed-size (one int
    per hash), which keeps the on-disk index small for large corpora.
    """
    tokens = sorted(set(re.findall(r"[a-z0-9]+", text.lower())))[:_MAX_TOKENS_FOR_SKETCH]
    if not tokens:
        return [0] * num_hashes
    signature = []
    for i in range(num_hashes):
        best = None
        for token in tokens:
            digest = hashlib.md5(f"{i}:{token}".encode("utf-8")).digest()
            value = int.from_bytes(digest[:4], "big")
            if best is None or value < best:
                best = value
        signature.append(best if best is not None else 0)
    return signature


def _token_hash_list(text, max_tokens=_MAX_TOKENS_FOR_EXACT):
    """Exact word-set hashes for short documents (deterministic Jaccard)."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not tokens or len(tokens) > max_tokens:
        return None
    return sorted(int.from_bytes(hashlib.md5(t.encode("utf-8")).digest()[:4], "big") for t in tokens)


def _estimate_jaccard(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def _near_duplicate_score(text, tokens, signature, entry):
    stored_tokens = entry.get("tokens")
    if tokens is not None and stored_tokens:
        a, b = set(tokens), set(stored_tokens)
        return len(a & b) / len(a | b) if (a | b) else 0.0
    return _estimate_jaccard(signature, entry.get("minhash"))


def _entry_paths(entry):
    paths = entry.get("paths")
    if isinstance(paths, list) and paths:
        return list(paths)
    fp = entry.get("filepath")
    return [fp] if fp else []


def find_duplicate_doc(text):
    """Return the stored index entry when the same text was already ingested."""
    config = _get_config()
    if not config["enabled"]:
        return None

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash)
    if not entry:
        return None
    entry["paths"] = _entry_paths(entry)
    return entry


def is_duplicate_doc(text, filename=None):
    """Check if document content was already ingested

    Args:
        text: Extracted text content
        filename: Original filename (for logging)

    Returns:
        tuple: (is_duplicate, original_filename_if_duplicate)
    """
    entry = find_duplicate_doc(text)
    if entry:
        return True, entry.get("filename", "unknown")
    return False, None


def find_near_duplicate(text):
    """Return (original_filename, score) for the closest near-duplicate, or None.

    Near-duplicates are flagged only; the caller still indexes the document
    (CDC 4.4: reported, never removed automatically).
    """
    config = _get_config()
    if not config["enabled"]:
        return None

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    try:
        threshold = float(os.environ.get("NEAR_DUP_THRESHOLD", str(_DEFAULT_NEAR_DUP_THRESHOLD)))
    except ValueError:
        threshold = _DEFAULT_NEAR_DUP_THRESHOLD
    signature = minhash_signature(text)
    tokens = _token_hash_list(text)

    best_entry, best_score = None, 0.0
    for stored_hash, entry in index.items():
        if stored_hash == doc_hash:
            continue
        if not entry.get("minhash") and not entry.get("tokens"):
            continue
        score = _near_duplicate_score(text, tokens, signature, entry)
        if score >= threshold and score > best_score:
            best_entry, best_score = entry, score

    if not best_entry:
        return None
    return best_entry.get("filename", "unknown"), round(best_score, 2)


def mark_doc_ingested(text, filename, file_path=None, file_hash=None):
    """Mark document content as ingested

    Args:
        text: Extracted text content
        filename: Original filename
        file_path: Full file path
        file_hash: Content fingerprint of the indexed file (primary hash)
    """
    config = _get_config()

    if not config["enabled"]:
        return

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash) or {}

    paths = _entry_paths(entry)
    if file_path and file_path not in paths:
        paths.append(file_path)
    primary = entry.get("filepath") or (paths[0] if paths else file_path)

    entry.update({
        "filename": entry.get("filename") or filename,
        "filepath": primary,
        "paths": paths,
        "ingested_at": entry.get("ingested_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
        "char_count": len(text),
        "minhash": entry.get("minhash") or minhash_signature(text),
    })
    tokens = _token_hash_list(text)
    if tokens is not None:
        entry["tokens"] = tokens
    if file_hash:
        entry["file_hash"] = entry.get("file_hash") or file_hash
    index[doc_hash] = entry

    _save_index()


def add_doc_alias(text, file_path):
    """Record another path for an already indexed document (duplicate file)."""
    config = _get_config()
    if not config["enabled"] or not file_path:
        return

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash)
    if not entry:
        return
    paths = _entry_paths(entry)
    if file_path not in paths:
        paths.append(file_path)
    entry["paths"] = paths
    index[doc_hash] = entry
    _save_index()


def sync_doc_paths(old_paths, new_paths, primary_path=None, filename=None):
    """Update or remove the dedup entry when a document is renamed/deleted."""
    if _doc_index is None:
        _load_index()
    index = _doc_index
    if not index:
        return False

    old_set = set(old_paths or [])
    for doc_hash, entry in list(index.items()):
        entry_paths = set(_entry_paths(entry))
        if not (entry_paths & old_set):
            continue
        if not new_paths:
            del index[doc_hash]
        else:
            paths = list(new_paths)
            entry["paths"] = paths
            entry["filepath"] = primary_path or paths[0]
            if filename:
                entry["filename"] = filename
            index[doc_hash] = entry
        _save_index()
        return True
    return False


def remove_doc_by_paths(paths):
    """Remove every dedup entry that lists one of these paths."""
    if _doc_index is None:
        _load_index()
    index = _doc_index
    if not index:
        return 0
    targets = set(paths or [])
    removed = 0
    for doc_hash, entry in list(index.items()):
        if set(_entry_paths(entry)) & targets:
            del index[doc_hash]
            removed += 1
    if removed:
        _save_index()
    return removed


def remove_doc_by_hash(doc_hash):
    """Remove one dedup entry by its text hash."""
    if _doc_index is None:
        _load_index()
    if doc_hash in _doc_index:
        del _doc_index[doc_hash]
        _save_index()
        return True
    return False


def clear_doc_index():
    """Clear the document dedup index"""
    global _doc_index, _doc_index_path

    config = _get_config()
    _doc_index = {}
    _doc_index_path = config["index_path"]

    if os.path.exists(config["index_path"]):
        os.remove(config["index_path"])


def get_doc_index_stats():
    """Get statistics about the doc dedup index

    Returns:
        dict: Index statistics
    """
    index = _load_index()

    return {
        "total_docs": len(index) if index else 0,
        "enabled": _get_config()["enabled"],
    }
