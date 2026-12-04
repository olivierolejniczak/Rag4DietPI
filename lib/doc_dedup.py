"""Document-level deduplication module

Feature: DOC_DEDUP_ENABLED
Introduced: dedup
Lifecycle: ACTIVE

Detects duplicate documents by hashing full extracted text content.
Skips entire documents that have identical content to previously ingested docs.
Saves ~90% storage on contract revisions with minor filename changes.
"""

import os
import json
import hashlib

_doc_index = None
_doc_index_path = None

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
    _doc_index_path = config["index_path"]
    
    if os.path.exists(_doc_index_path):
        try:
            with open(_doc_index_path, 'r') as f:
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
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(_doc_index_path), exist_ok=True)
    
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

def is_duplicate_doc(text, filename=None):
    """Check if document content was already ingested
    
    Args:
        text: Extracted text content
        filename: Original filename (for logging)
    
    Returns:
        tuple: (is_duplicate, original_filename_if_duplicate)
    """
    config = _get_config()
    
    if not config["enabled"]:
        return False, None
    
    global _doc_index
    if _doc_index is None:
        _load_index()
    
    doc_hash = get_doc_content_hash(text)
    
    if doc_hash in _doc_index:
        original = _doc_index[doc_hash].get("filename", "unknown")
        return True, original
    
    return False, None

def mark_doc_ingested(text, filename, file_path=None):
    """Mark document content as ingested
    
    Args:
        text: Extracted text content
        filename: Original filename
        file_path: Full file path
    """
    config = _get_config()
    
    if not config["enabled"]:
        return
    
    global _doc_index
    if _doc_index is None:
        _load_index()
    
    doc_hash = get_doc_content_hash(text)
    
    import time
    _doc_index[doc_hash] = {
        "filename": filename,
        "filepath": file_path,
        "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "char_count": len(text),
    }
    
    _save_index()

def clear_doc_index():
    """Clear the document dedup index"""
    global _doc_index
    
    config = _get_config()
    _doc_index = {}
    
    if os.path.exists(config["index_path"]):
        os.remove(config["index_path"])

def get_doc_index_stats():
    """Get statistics about the doc dedup index
    
    Returns:
        dict: Index statistics
    """
    global _doc_index
    if _doc_index is None:
        _load_index()
    
    return {
        "total_docs": len(_doc_index) if _doc_index else 0,
        "enabled": _get_config()["enabled"],
    }
