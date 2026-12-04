"""Chunk Type Filtering for csv Dual CSV Ingestion

Feature: CSV_NL_DUAL_MODE
Introduced: csv
Lifecycle: ACTIVE

When CSV files are ingested in dual mode, each row produces TWO chunks:
  - structured: "Col1: val1 | Col2: val2 | ..."
  - natural_language: "Company X located in Paris..."

This module helps filter/boost results based on chunk type.
"""

import os


def _get_config():
    return {
        "prefer_nl": os.environ.get("CSV_PREFER_NL", "true").lower() == "true",
        "boost_nl": float(os.environ.get("CSV_NL_BOOST", "1.2")),
        "dedupe_same_row": os.environ.get("CSV_DEDUPE_ROW", "true").lower() == "true",
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def filter_csv_chunks(chunks, query=None):
    """Filter and boost chunks based on type for CSV dual ingestion
    
    Args:
        chunks: List of chunk dicts from retrieval
        query: Optional query for context-aware filtering
    
    Returns:
        list: Filtered/boosted chunks
    """
    config = _get_config()
    
    if not chunks:
        return chunks
    
    # Check if we have mixed chunk types
    chunk_types = set()
    for c in chunks:
        ct = c.get('chunk_type') or c.get('format', '')
        if 'struct' in ct.lower():
            chunk_types.add('structured')
        elif 'natural' in ct.lower() or 'nl' in ct.lower():
            chunk_types.add('natural_language')
    
    # If only one type, return as-is
    if len(chunk_types) <= 1:
        return chunks
    
    # Apply NL boost if configured
    if config['prefer_nl'] and config['boost_nl'] != 1.0:
        for chunk in chunks:
            ct = chunk.get('chunk_type') or chunk.get('format', '')
            if 'natural' in ct.lower() or 'nl' in ct.lower():
                # Boost score
                for score_key in ['rerank_score', 'rrf_score', 'score']:
                    if score_key in chunk:
                        chunk[score_key] = float(chunk[score_key]) * config['boost_nl']
                        break
    
    # Dedupe same-row results (keep best scoring)
    if config['dedupe_same_row']:
        seen_rows = {}  # (filename, row_index) -> best chunk
        
        for chunk in chunks:
            filename = chunk.get('filename', '')
            row_idx = chunk.get('row_index', chunk.get('chunk_index', -1))
            row_indices = chunk.get('row_indices', [row_idx])
            
            # Get score
            score = 0
            for score_key in ['rerank_score', 'rrf_score', 'score']:
                if score_key in chunk:
                    score = float(chunk[score_key])
                    break
            
            # Check each row index (for merged chunks)
            for ri in row_indices[:1]:  # Use first row index as key
                key = (filename, ri)
                if key not in seen_rows or score > seen_rows[key][0]:
                    seen_rows[key] = (score, chunk)
        
        # Rebuild list with best chunks only
        chunks = [item[1] for item in sorted(seen_rows.values(), key=lambda x: -x[0])]
    
    return chunks


def get_chunk_type_stats(chunks):
    """Get statistics about chunk types in results"""
    stats = {
        'total': len(chunks),
        'structured': 0,
        'natural_language': 0,
        'other': 0,
    }
    
    for chunk in chunks:
        ct = chunk.get('chunk_type') or chunk.get('format', '')
        if 'struct' in ct.lower():
            stats['structured'] += 1
        elif 'natural' in ct.lower() or 'nl' in ct.lower():
            stats['natural_language'] += 1
        else:
            stats['other'] += 1
    
    return stats
