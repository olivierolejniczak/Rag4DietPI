"""Main document ingestion pipeline

Feature: DOC_DEDUP_ENABLED (dedup)
Introduced: dedup
Lifecycle: ACTIVE

Feature: SPARSE_EMBED_ENABLED (hybrid)
Introduced: hybrid
Lifecycle: ACTIVE

Generates both dense and sparse vectors for native Qdrant hybrid search.
Falls back to dense-only when sparse embeddings unavailable.
dedup: Adds document-level dedup to skip entire duplicate documents.
"""

import os
import sys
import json
import hashlib
import re
import time

# Suppress OpenCV/OpenGL warnings on headless systems
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("UNSTRUCTURED_USE_GPU", "false")

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unstructured_parser import parse_document, get_supported_extensions, sanitize_fs_text
from smart_chunker import smart_chunk, smart_chunk_paginated
from embedding_helper import get_embedding, get_embeddings_batch, get_embedding_dimension

# contextual: Anthropic-style contextual retrieval (contextualize embedding
# input only, leave the payload text shown to the user/LLM untouched)
from contextual_retrieval import is_enabled as contextual_retrieval_enabled, contextualize_chunks

# raptor: recursive cluster summaries for long, multi-section documents
from raptor import is_enabled as raptor_enabled, should_apply as raptor_should_apply, build_tree as raptor_build_tree

# collections: one Qdrant collection per top-level folder under the
# documents root, so unrelated document sets never leak into each other's
# search results.
from collection_utils import collection_for_path

# Import sparse embedding helper (hybrid)
from sparse_embedding_helper import (
    is_sparse_embed_available,
    get_sparse_embeddings_batch,
    get_sparse_model_info,
)

# Import hybrid Qdrant interface (hybrid)
from qdrant_hybrid_helper import (
    ensure_hybrid_collection,
    upload_hybrid_points,
    delete_collection,
    get_hybrid_mode,
)

# Legacy imports for fallback
from qdrant_client_helper import (
    ensure_collection,
    upload_points,
    get_client_mode,
    check_collection_status,
    delete_orphan_chunks,
)

# dedup: Document-level dedup
from doc_dedup import (
    is_duplicate_doc,
    mark_doc_ingested,
    get_doc_index_stats,
)

# title: filenames and their parent folders often carry identifying info that
# never appears in the body text itself (e.g. a folder naming a property, a
# filename naming a person, date, or location). That info lives only in
# Qdrant payload metadata otherwise, so it's invisible to embeddings and to
# the LLM unless --citations is passed - and even then the model won't
# reliably treat a bracketed filename as a factual claim.
# Baking a readable title into the chunk text makes it real, searchable content.
def derive_filename_title(rel_path):
    """Turn a path (relative to the documents root, may include parent
    folders) into a readable title line - strips the extension, normalizes
    underscores/dashes within each segment, and joins folder segments with
    " / " so identifying info in parent folder names isn't lost."""
    rel_path = os.path.splitext(rel_path)[0]
    segments = [s for s in rel_path.split(os.sep) if s not in ("", ".", "..")]
    segments = [re.sub(r'\s+', ' ', re.sub(r'[_\-]+', ' ', s)).strip() for s in segments]
    return " / ".join(s for s in segments if s)

def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def page_aligned_chunking_enabled():
    return os.environ.get("PAGE_ALIGNED_CHUNKING_ENABLED", "false").lower() == "true"

def get_file_hash(file_path):
    """Calculate MD5 hash of file"""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    return hasher.hexdigest()

def is_file_processed(file_path, tracking_dir=".ingest_tracking"):
    """Check if file was already processed"""
    file_hash = get_file_hash(file_path)
    track_file = os.path.join(tracking_dir, f"{file_hash}.json")
    return os.path.exists(track_file)

def mark_file_processed(file_path, metadata, tracking_dir=".ingest_tracking"):
    """Mark file as processed"""
    os.makedirs(tracking_dir, exist_ok=True)
    file_hash = get_file_hash(file_path)
    track_file = os.path.join(tracking_dir, f"{file_hash}.json")
    with open(track_file, 'w') as f:
        json.dump({
            "file": sanitize_fs_text(file_path),
            "hash": file_hash,
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": metadata,
        }, f, indent=2)

def ingest_file(file_path, qdrant_host, collection_name, chunk_size=500, chunk_overlap=80, 
                debug=False, force=False):
    """Ingest a single file with hybrid vectors (hybrid)
    
    Args:
        file_path: Path to document
        qdrant_host: Qdrant host URL
        collection_name: Collection name
        chunk_size: Target chunk size
        chunk_overlap: Chunk overlap
        debug: Enable debug output
        force: Force re-ingestion
    
    Returns:
        dict: Ingestion result
    """
    filename = sanitize_fs_text(os.path.basename(file_path))
    file_path_display = sanitize_fs_text(file_path)
    sparse_enabled = os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true"

    # title: path relative to the documents root, when resolvable - carries
    # parent folder names (property/tenant identity, etc.) into the title.
    # Falls back to the bare filename for files outside docs_root or when
    # DOCUMENTS_DIR isn't set up as an ancestor (e.g. one-off --url ingests).
    docs_root = os.environ.get("DOCUMENTS_DIR", "./documents")
    rel_path = os.path.relpath(os.path.abspath(file_path), os.path.abspath(docs_root))
    if rel_path.startswith(".."):
        rel_path = filename
    rel_path = sanitize_fs_text(rel_path)

    # Check if already processed
    if not force and is_file_processed(file_path):
        return {"status": "skipped", "filename": filename, "reason": "already processed"}
    
    # Check extension
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in get_supported_extensions():
        return {"status": "skipped", "filename": filename, "reason": f"unsupported ({ext})"}
    
    # Parse document
    text, parse_meta = parse_document(
        file_path,
        strategy=os.environ.get("UNSTRUCTURED_STRATEGY", "auto"),
        ocr_languages=os.environ.get("UNSTRUCTURED_OCR_LANGUAGES", "eng+fra"),
    )
    
    if not text or "error" in parse_meta:
        error = parse_meta.get("error", "No text extracted")
        return {"status": "error", "filename": filename, "error": error}
    
    # dedup: Document-level dedup - check if same content already ingested
    doc_dedup_enabled = os.environ.get("DOC_DEDUP_ENABLED", "true").lower() == "true"
    if doc_dedup_enabled and not force:
        is_dup, original_file = is_duplicate_doc(text, filename)
        if is_dup:
            return {
                "status": "skipped", 
                "filename": filename, 
                "reason": f"duplicate content (same as {original_file})"
            }
    
    # Chunk text. page: page-aligned chunking never merges content across a
    # page boundary and tags each chunk with page_number (requires the parser
    # to have inserted page markers, i.e. PAGE_ALIGNED_CHUNKING_ENABLED=true -
    # falls back to plain smart_chunk() output otherwise, see smart_chunker.py).
    chunker = smart_chunk_paginated if page_aligned_chunking_enabled() else smart_chunk
    chunks = chunker(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=_int_env("MIN_CHUNK_SIZE", 100),
        max_chunk_size=_int_env("MAX_CHUNK_SIZE", 1200),
    )
    
    if not chunks:
        return {"status": "empty", "filename": filename}

    # title: prepend a readable title line derived from the filename to every
    # chunk's text, so identifying info that only lives in the filename (names,
    # addresses, etc.) becomes real embedded/retrievable/promptable content.
    title = derive_filename_title(rel_path)
    if title:
        for c in chunks:
            c["text"] = f"[Document : {title}]\n\n{c['text']}"
            c["char_count"] = len(c["text"])

    # contextual: generate a short situating sentence per chunk with the
    # cheapest model tier, and embed contexte+chunk instead of the chunk
    # alone. The payload "text" below stays the plain chunk (with title),
    # unchanged - only the embedding input is contextualized.
    if contextual_retrieval_enabled():
        t_ctx_start = time.time()
        contextualize_chunks(text, chunks, debug=debug)
        if debug:
            print(f"    [contextual] {len(chunks)} chunks contextualises en {time.time() - t_ctx_start:.1f}s")

    # raptor: build recursive cluster summaries on long documents only, so
    # multi-section synthesis questions can hit a summary node directly.
    # Runs after contextual retrieval so summary nodes (already synthetic)
    # never themselves get contextualized. Added as plain extra chunks -
    # embedded/uploaded through the exact same path as leaf chunks below.
    if raptor_enabled() and raptor_should_apply(text):
        t_raptor_start = time.time()
        raptor_chunks = raptor_build_tree(chunks, debug=debug)
        chunks.extend(raptor_chunks)
        if debug:
            print(f"    [raptor] {len(raptor_chunks)} resumes generes en {time.time() - t_raptor_start:.1f}s")

    # Ensure collection exists (hybrid: hybrid collection with named vectors)
    dimension = get_embedding_dimension()
    use_sparse = sparse_enabled and is_sparse_embed_available()

    # Validate an existing collection matches our model/schema before writing.
    # A mismatch otherwise causes silent upsert failures, so fail loudly with
    # guidance instead of reporting a generic "Upload failed".
    status = check_collection_status(collection_name, expected_dim=dimension, expect_sparse=use_sparse)
    if status["status"] == "unreachable":
        return {"status": "error", "filename": filename, "error": f"Qdrant unreachable: {status['detail']}"}
    if status["status"] in ("dim_mismatch", "schema_mismatch"):
        return {"status": "error", "filename": filename, "error": status["detail"]}

    if use_sparse:
        ensure_hybrid_collection(collection_name)
    else:
        ensure_collection(qdrant_host, collection_name, dimension)
    
    # Generate embeddings. contextual: embed_text (contexte+chunk) when
    # present, falling back to the plain chunk text otherwise - dense and
    # sparse both benefit from the added context per Anthropic's paper.
    texts = [c.get("embed_text") or c["text"] for c in chunks]

    # Dense embeddings
    dense_embeddings = get_embeddings_batch(texts)

    # Sparse embeddings (hybrid)
    sparse_embeddings = None
    if sparse_enabled and is_sparse_embed_available():
        sparse_embeddings = get_sparse_embeddings_batch(texts)
    
    # Prepare points for Qdrant. Use a 60-bit file hash (15 hex chars): it
    # leaves headroom for the +chunk_index offset below while making cross-file
    # id collisions negligible. The old 8-hex/32-bit id collided within tens of
    # thousands of files (two files could silently overwrite each other's points).
    base_id = int(hashlib.md5(file_path_display.encode("utf-8")).hexdigest()[:15], 16)
    
    if sparse_enabled and sparse_embeddings:
        # Hybrid points with named vectors (hybrid)
        points = []
        for i, (chunk, dense_emb, sparse_emb) in enumerate(zip(chunks, dense_embeddings, sparse_embeddings)):
            point_id = base_id + i
            points.append({
                "id": point_id,
                "dense_vector": dense_emb,
                "sparse_vector": sparse_emb,
                "payload": {
                    "text": chunk["text"],
                    "filename": filename,
                    "filepath": file_path_display,
                    "chunk_index": i,
                    "chunk_type": chunk.get("type", "unknown"),
                    "char_count": chunk.get("char_count", len(chunk["text"])),
                    "parser": "unstructured",
                    "sparse_model": os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1"),
                    "context": chunk.get("context") or None,
                    "raptor_layer": chunk.get("raptor_layer"),
                    "page_number": chunk.get("page_number"),
                    "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            })
        
        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_hybrid_points(collection_name, points, batch_size)
    else:
        # Legacy dense-only points
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, dense_embeddings)):
            point_id = base_id + i
            points.append({
                "id": point_id,
                "vector": embedding,
                "payload": {
                    "text": chunk["text"],
                    "filename": filename,
                    "filepath": file_path_display,
                    "chunk_index": i,
                    "chunk_type": chunk.get("type", "unknown"),
                    "char_count": chunk.get("char_count", len(chunk["text"])),
                    "parser": "unstructured",
                    "context": chunk.get("context") or None,
                    "raptor_layer": chunk.get("raptor_layer"),
                    "page_number": chunk.get("page_number"),
                    "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            })

        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_points(qdrant_host, collection_name, points, batch_size)
    
    if not success:
        return {"status": "error", "filename": filename, "error": "Upload failed"}

    # Remove any stale chunks left over from a previous, longer version of this
    # file. Re-ingesting a shortened document overwrites indices 0..N-1 by id
    # but would otherwise orphan the old tail (index >= N).
    delete_orphan_chunks(collection_name, file_path_display, len(chunks))

    # Mark as processed
    mark_file_processed(file_path, {
        "chunks": len(chunks),
        "parser": "unstructured",
        "dimension": dimension,
        "sparse_enabled": sparse_enabled and sparse_embeddings is not None,
        "sparse_model": os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1") if sparse_embeddings else None,
    })
    
    # dedup: Mark document content as ingested for dedup
    if doc_dedup_enabled:
        mark_doc_ingested(text, filename, file_path_display)
    
    return {
        "status": "success",
        "filename": filename,
        "chunks": len(chunks),
        "chars": len(text),
        "sparse": sparse_embeddings is not None,
    }

def ingest_directory(docs_dir, qdrant_host, collection_name, chunk_size=500,
                     chunk_overlap=80, debug=False, force=False, collection_root=None):
    """Ingest all documents in directory

    Args:
        docs_dir: Directory to walk for files to ingest (may be the
            documents root itself or one specific subfolder within it)
        qdrant_host: Qdrant host URL
        collection_name: Base collection name (per-file collection is derived
            from the file's top-level folder under collection_root; see
            collection_utils.collection_for_path)
        chunk_size: Target chunk size
        chunk_overlap: Chunk overlap
        debug: Enable debug output
        force: Force re-ingestion
        collection_root: Documents root used to derive each file's top-level
            folder for collection naming. Must stay the true documents root
            even when docs_dir points at one specific subfolder, or nested
            folders within that subfolder would be mistaken for top-level
            folders and each get split into their own collection. Defaults
            to docs_dir when not given (docs_dir already is the root).

    Returns:
        dict: Summary of ingestion
    """
    collection_root = collection_root or docs_dir
    supported = get_supported_extensions()
    results = {"success": 0, "skipped": 0, "errors": 0, "files": []}

    # Find all files
    files = []
    for root, _, filenames in os.walk(docs_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported:
                files.append(os.path.join(root, filename))

    if not files:
        print(f"No supported files found in {docs_dir}")
        return results

    total = len(files)
    print(f"Found {total} documents to process")
    print("")

    for i, file_path in enumerate(files, 1):
        filename = sanitize_fs_text(os.path.basename(file_path))
        file_collection = collection_for_path(file_path, collection_root, collection_name)

        # Always show progress line with flush
        collection_tag = f" [{file_collection}]" if file_collection != collection_name else ""
        print(f"  [{i}/{total}] {filename}{collection_tag}", end="", flush=True)

        # Show file size for large files
        try:
            file_size = os.path.getsize(file_path)
            if file_size > 1024 * 1024:  # > 1MB
                print(f" ({file_size // (1024*1024)}MB)", end="", flush=True)
        except Exception:
            pass

        result = ingest_file(
            file_path, qdrant_host, file_collection,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=force,
        )

        results["files"].append(result)
        
        # Show result on same line
        if result["status"] == "success":
            results["success"] += 1
            chunks = result.get("chunks", 0)
            chars = result.get("chars", 0)
            sparse = result.get("sparse", False)
            sparse_tag = " +sparse" if sparse else ""
            print(f" -> OK ({chunks} chunks, {chars} chars{sparse_tag})")
        elif result["status"] == "skipped":
            results["skipped"] += 1
            reason = result.get("reason", "already processed")
            print(f" -> SKIP ({reason})")
        else:
            results["errors"] += 1
            err = result.get("error", "unknown")[:50]
            print(f" -> ERROR: {err}")
    
    return results

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Document Ingestion dedup")
    parser.add_argument("path", nargs="?", help="File or directory to ingest")
    parser.add_argument("--force", action="store_true", help="Force re-ingestion")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate collection")
    args = parser.parse_args()
    
    # Load config
    qdrant_host = os.environ.get("QDRANT_HOST", "http://localhost:6333")
    collection_name = os.environ.get("COLLECTION_NAME", "documents")
    chunk_size = _int_env("CHUNK_SIZE", 500)
    chunk_overlap = _int_env("CHUNK_OVERLAP", 80)
    docs_dir = os.environ.get("DOCUMENTS_DIR", "./documents")
    debug = args.debug or os.environ.get("DEBUG", "false").lower() == "true"
    
    # Show mode info
    client_mode = get_client_mode()
    hybrid_mode = get_hybrid_mode()
    sparse_info = get_sparse_model_info()
    
    print(f"Qdrant mode: {client_mode}")
    print(f"Hybrid mode: {hybrid_mode}")
    print(f"Sparse model: {sparse_info['model']} (available: {sparse_info['available']})")
    print("")
    
    # Recreate collection(s) if requested. Since documents are split across
    # one collection per top-level folder, this must clear all of them, not
    # just the base collection, or stale per-folder collections would survive
    # a "start fresh" re-ingestion.
    if args.recreate:
        from collection_utils import list_ingest_collections
        from qdrant_client_helper import get_client
        client, _ = get_client()
        targets = list_ingest_collections(client, collection_name) if client else [collection_name]
        print(f"Recreating collection(s): {', '.join(targets)}")
        for name in targets:
            delete_collection(name)
        # Clear tracking files
        import shutil
        if os.path.exists(".ingest_tracking"):
            shutil.rmtree(".ingest_tracking")
            os.makedirs(".ingest_tracking")
        # Clear dedup index (dedup)
        dedup_index = os.environ.get("DOC_DEDUP_INDEX", "cache/doc_dedup.json")
        if os.path.exists(dedup_index):
            os.remove(dedup_index)
            print(f"[OK] Dedup index cleared: {dedup_index}")
        print("[OK] Collection deleted, tracking cleared")
        print("")
    
    # Determine path
    path = args.path or docs_dir
    
    if os.path.isfile(path):
        file_collection = collection_for_path(path, docs_dir, collection_name)
        result = ingest_file(
            path, qdrant_host, file_collection,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=args.force,
        )
        print(f"Result: {result['status']}")
    elif os.path.isdir(path):
        results = ingest_directory(
            path, qdrant_host, collection_name,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=args.force,
            collection_root=docs_dir,
        )
        print(f"\nIngestion complete:")
        print(f"  Success: {results['success']}")
        print(f"  Skipped: {results['skipped']}")
        print(f"  Errors: {results['errors']}")
    else:
        print(f"Path not found: {path}")
        sys.exit(1)

if __name__ == "__main__":
    main()
