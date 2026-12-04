"""csv Ingestion Entry Point with Dual CSV Support

Feature: CSV_NL_DUAL_MODE
Introduced: csv
Lifecycle: ACTIVE

Wraps the standard ingestion to add:
1. CSV/Excel detection
2. Dual chunk generation (structured + natural language)
3. Efficient batch processing for large files
"""

import os
import sys
import hashlib

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _get_config():
    """Get csv configuration"""
    return {
        "csv_nl_enabled": os.environ.get("CSV_NL_TRANSFORM_ENABLED", "true").lower() == "true",
        "csv_dual_mode": os.environ.get("CSV_NL_DUAL_MODE", "true").lower() == "true",
        "merge_chunks": os.environ.get("CSV_MERGE_CHUNKS", "true").lower() == "true",
        "merge_target": _int_env("CSV_MERGE_TARGET", 400),
        "merge_max": _int_env("CSV_MERGE_MAX", 800),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def ingest_file_csv(filepath, qdrant_host, collection_name, **kwargs):
    """csv file ingestion with dual CSV support
    
    For CSV/Excel files: generates both structured and NL chunks
    For other files: falls back to standard ingestion
    """
    from csv_dual_ingest import is_tabular_file, get_dual_chunks_for_file, merge_small_chunks
    from ingest_main import ingest_file, get_client_mode, get_hybrid_mode, get_sparse_model_info, ensure_collection, upload_points
    from ingest_main import ensure_collection, get_embeddings_batch, upload_points
    
    config = _get_config()
    debug = kwargs.get('debug', config['debug'])
    force = kwargs.get('force', False)
    
    # Check if tabular file and dual mode enabled
    if not is_tabular_file(filepath) or not config['csv_nl_enabled']:
        # Use standard ingestion
        return ingest_file(filepath, qdrant_host, collection_name, **kwargs)
    
    filename = os.path.basename(filepath)
    
    if debug:
        print(f"[csv] Processing tabular file: {filename}")
    
    # Generate dual chunks
    chunks = get_dual_chunks_for_file(filepath)
    
    if not chunks:
        # Fallback to standard ingestion
        if debug:
            print(f"[csv] Dual chunk generation failed, using standard ingestion")
        return ingest_file(filepath, qdrant_host, collection_name, **kwargs)
    
    # Optionally merge small chunks
    if config['merge_chunks']:
        original_count = len(chunks)
        chunks = merge_small_chunks(chunks, config['merge_target'], config['merge_max'])
        if debug:
            print(f"[csv] Merged {original_count} -> {len(chunks)} chunks")
    
    # Compute file hash for dedup
    with open(filepath, 'rb') as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    
    # Generate embeddings
    texts = [c['text'] for c in chunks]
    
    if debug:
        print(f"[csv] Generating embeddings for {len(texts)} chunks...")
    
    try:
        embeddings = get_embeddings_batch(texts)
    except Exception as e:
        return {
            "status": "error",
            "error": f"Embedding failed: {e}",
            "file": filename,
        }
    
    # Prepare payloads
    payloads = []
    for i, chunk in enumerate(chunks):
        payload = {
            "text": chunk['text'],
            "source": filepath,
            "filename": filename,
            "file_hash": file_hash,
            "chunk_index": i,
            "chunk_type": chunk.get('chunk_type', 'unknown'),
            "format": chunk.get('format', ''),
            "row_indices": chunk.get('row_indices', []),
            "merged_count": chunk.get('merged_count', 1),
            "parser": "csv_dual_csv",
        }
        payloads.append(payload)
    
    # Store in Qdrant
    try:
        from embedding_helper import get_embedding_dimension
        from qdrant_hybrid_helper import ensure_hybrid_collection, upload_hybrid_points
        from sparse_embedding_helper import is_sparse_embed_available, get_sparse_embeddings_batch
        import uuid
        import hashlib
        
        sparse_enabled = os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true"
        
        # Ensure hybrid collection exists
        ensure_hybrid_collection(collection_name)
        
        # Generate sparse embeddings for hybrid search
        sparse_embeddings = None
        if sparse_enabled and is_sparse_embed_available():
            sparse_embeddings = get_sparse_embeddings_batch(texts)
        
        # Build hybrid points
        base_id = int(hashlib.md5(filepath.encode()).hexdigest()[:8], 16)
        points = []
        
        for i, (embedding, payload) in enumerate(zip(embeddings, payloads)):
            point = {
                "id": base_id + i,
                "dense_vector": embedding if isinstance(embedding, list) else embedding.tolist(),
                "payload": payload,
            }
            
            # Add sparse vector if available
            if sparse_embeddings and i < len(sparse_embeddings):
                point["sparse_vector"] = sparse_embeddings[i]
            
            points.append(point)
        
        # Upload with hybrid format
        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_hybrid_points(collection_name, points, batch_size)
        
        if not success:
            raise Exception("Hybrid upload returned False")
    except Exception as e:
        return {
            "status": "error", 
            "error": f"Storage failed: {e}",
            "file": filename,
        }
    
    # Count by type
    struct_count = sum(1 for c in chunks if c.get('chunk_type') == 'structured')
    nl_count = sum(1 for c in chunks if c.get('chunk_type') == 'natural_language')
    
    return {
        "status": "success",
        "file": filename,
        "chunks": len(chunks),
        "structured_chunks": struct_count,
        "nl_chunks": nl_count,
        "chars": sum(len(c['text']) for c in chunks),
        "parser": "csv_dual_csv",
    }


def ingest_directory_csv(dirpath, qdrant_host, collection_name, **kwargs):
    """csv directory ingestion with dual CSV support"""
    from ingest_main import ingest_directory
    from csv_dual_ingest import is_tabular_file
    
    config = _get_config()
    debug = kwargs.get('debug', config['debug'])
    force = kwargs.get('force', False)
    
    # Get list of files
    from unstructured_parser import get_supported_extensions
    supported_ext = get_supported_extensions()
    
    files = []
    for root, dirs, filenames in os.walk(dirpath):
        # Skip hidden directories
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_ext:
                files.append(os.path.join(root, fname))
    
    if not files:
        return {"success": 0, "skipped": 0, "errors": 0, "files": []}
    
    results = {
        "success": 0,
        "skipped": 0,
        "errors": 0,
        "files": [],
        "total_chunks": 0,
        "structured_chunks": 0,
        "nl_chunks": 0,
    }
    
    print(f"Processing {len(files)} files...")
    print("")
    
    for i, filepath in enumerate(files):
        filename = os.path.basename(filepath)
        print(f"[{i+1}/{len(files)}] {filename}", end="", flush=True)
        
        # Use csv ingestion for tabular files
        if is_tabular_file(filepath) and config['csv_nl_enabled']:
            result = ingest_file_csv(filepath, qdrant_host, collection_name, **kwargs)
        else:
            # Standard ingestion for non-tabular
            from ingest_main import ingest_file
            result = ingest_file(filepath, qdrant_host, collection_name, **kwargs)
        
        results["files"].append(result)
        
        if result["status"] == "success":
            results["success"] += 1
            chunks = result.get("chunks", 0)
            results["total_chunks"] += chunks
            results["structured_chunks"] += result.get("structured_chunks", 0)
            results["nl_chunks"] += result.get("nl_chunks", 0)
            
            struct = result.get("structured_chunks", 0)
            nl = result.get("nl_chunks", 0)
            if struct or nl:
                print(f" -> OK ({struct} struct + {nl} NL chunks)")
            else:
                print(f" -> OK ({chunks} chunks)")
        elif result["status"] == "skipped":
            results["skipped"] += 1
            print(f" -> SKIP ({result.get('reason', 'cached')})")
        else:
            results["errors"] += 1
            print(f" -> ERROR: {result.get('error', 'unknown')[:50]}")
    
    return results
