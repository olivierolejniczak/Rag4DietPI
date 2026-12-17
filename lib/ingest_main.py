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
import shutil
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
    document_points_filter,
    set_payload_by_filter,
    delete_points_by_filter,
    scroll_points_by_filter,
    upsert_raw_points,
    ensure_collection_matching_points,
)

# dedup: Document-level dedup
from doc_dedup import (
    find_duplicate_doc,
    find_near_duplicate,
    add_doc_alias,
    sync_doc_paths,
    remove_doc_by_paths,
    get_doc_content_hash,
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


def _tracking_dir():
    """Tracking directory (override with INGEST_TRACKING_DIR, e.g. in tests)."""
    return os.environ.get("INGEST_TRACKING_DIR", ".ingest_tracking")


def _tracking_file(file_hash, tracking_dir=None):
    return os.path.join(tracking_dir or _tracking_dir(), f"{file_hash}.json")


def is_file_processed(file_path, tracking_dir=None, file_hash=None):
    """Check if file was already processed (by content hash)"""
    file_hash = file_hash or get_file_hash(file_path)
    return os.path.exists(_tracking_file(file_hash, tracking_dir))


def load_tracking_entry(file_hash, tracking_dir=None):
    """Load one tracking record; old records only have "file", not "paths"."""
    path = _tracking_file(file_hash, tracking_dir)
    try:
        with open(path, 'r') as f:
            entry = json.load(f)
    except Exception:
        return None
    if not isinstance(entry, dict):
        return None
    entry.setdefault("hash", file_hash)
    paths = entry.get("paths")
    if not isinstance(paths, list) or not paths:
        paths = [entry["file"]] if entry.get("file") else []
    entry["paths"] = paths
    entry.setdefault("points_hash", entry.get("points_hash") or file_hash)
    return entry


def _write_tracking_entry(file_hash, entry, tracking_dir=None):
    tracking_dir = tracking_dir or _tracking_dir()
    os.makedirs(tracking_dir, exist_ok=True)
    payload = {k: v for k, v in entry.items() if not k.startswith("_")}
    payload["hash"] = file_hash
    with open(_tracking_file(file_hash, tracking_dir), 'w') as f:
        json.dump(payload, f, indent=2)


def mark_file_processed(file_path, metadata, tracking_dir=None, file_hash=None,
                        collection=None, doc_hash=None, points_hash=None):
    """Mark file as processed, keeping every path already known for this hash.

    points_hash is the content hash whose vectors are stored in Qdrant. It is
    the file hash for a normal ingest, or the primary file hash for a text
    duplicate indexed once (CDC 4.4).
    """
    file_path_display = sanitize_fs_text(file_path)
    file_hash = file_hash or get_file_hash(file_path)
    entry = load_tracking_entry(file_hash, tracking_dir) or {}
    paths = list(entry.get("paths") or [])
    if file_path_display not in paths:
        paths.append(file_path_display)
    entry.update({
        "file": paths[0] if paths else file_path_display,
        "paths": paths,
        "hash": file_hash,
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metadata": metadata,
    })
    if collection:
        entry["collection"] = collection
    if doc_hash:
        entry["doc_hash"] = doc_hash
    entry["points_hash"] = points_hash or entry.get("points_hash") or file_hash
    entry["payload_paths"] = [file_path_display]
    _write_tracking_entry(file_hash, entry, tracking_dir)
    return entry


def _write_alias_tracking(file_hash, file_path_display, primary_hash, collection_name, doc_hash):
    """Track a text-duplicate file as an alias of the already indexed document."""
    entry = load_tracking_entry(file_hash) or {}
    paths = list(entry.get("paths") or [])
    if file_path_display not in paths:
        paths.append(file_path_display)
    entry.update({
        "file": paths[0],
        "paths": paths,
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "collection": collection_name,
        "doc_hash": doc_hash,
        "points_hash": primary_hash,
        "payload_paths": entry.get("payload_paths", []),
        "metadata": {"alias_of": primary_hash},
    })
    _write_tracking_entry(file_hash, entry)


_parser_version_cache = None


def get_parser_version():
    """Version string of the extraction parser (CDC 4.4, stored per passage)."""
    global _parser_version_cache
    if _parser_version_cache is None:
        try:
            from importlib.metadata import version
            _parser_version_cache = f"unstructured-{version('unstructured')}"
        except Exception:
            _parser_version_cache = "unstructured"
    return _parser_version_cache


def _chunker_version(chunk_size, chunk_overlap):
    parent = os.environ.get("PARENT_CHUNKING_ENABLED", "false").lower() == "true"
    return (f"smart_chunk:size={chunk_size}:overlap={chunk_overlap}"
            f":page={int(page_aligned_chunking_enabled())}:parents={int(parent)}")


def _embedding_model_name():
    return os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")


def _chunk_section(chunk):
    """Section heading kept for provenance (chunker section_path or markdown heading)."""
    section = chunk.get("section_path") or chunk.get("section")
    if section:
        return section
    match = re.search(r"(?m)^#{1,6}\s+(.+)$", chunk.get("text", ""))
    return match.group(1).strip() if match else None


def _build_payload(chunk, index, filename, file_path_display, paths, file_hash,
                   parser_version, chunker_version, embedding_model, sparse_model=None):
    """Build one passage payload with provenance and versions (CDC 4.4)."""
    payload = {
        "text": chunk["text"],
        "filename": filename,
        "filepath": file_path_display,
        "paths": paths,
        "chunk_index": index,
        "chunk_type": chunk.get("type", "unknown"),
        "char_count": chunk.get("char_count", len(chunk["text"])),
        "parser": "unstructured",
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "embedding_model": embedding_model,
        "content_hash": file_hash,
        "section_path": _chunk_section(chunk),
        "parent_id": chunk.get("parent_id"),
        "parent_text": chunk.get("parent_text"),
        "context": chunk.get("context") or None,
        "raptor_layer": chunk.get("raptor_layer"),
        "page_number": chunk.get("page_number"),
        "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if sparse_model:
        payload["sparse_model"] = sparse_model
    return payload


def clear_query_cache(cache_dir=None):
    """Drop cached answers after a document is changed, moved or removed."""
    base = cache_dir or os.environ.get("CACHE_DIR", "./cache")
    queries = os.path.join(base, "queries")
    if os.path.isdir(queries):
        shutil.rmtree(queries)
        os.makedirs(queries, exist_ok=True)
        return True
    return False


def _is_under(path, root):
    try:
        p = os.path.realpath(os.path.abspath(path))
        r = os.path.realpath(os.path.abspath(root))
        return p == r or p.startswith(r + os.sep)
    except Exception:
        return False


def move_document_points(old_collection, new_collection, points_filter, payload_updates):
    """Move a document's points to another collection without re-embedding.

    Used when a rename changes the top-level folder (thus the per-folder
    collection). Vectors and point ids are kept unchanged (CDC 4.4).
    """
    points = scroll_points_by_filter(old_collection, points_filter)
    if points is None:
        return False
    if not points:
        return True
    sample = points[0].get("vector")
    if not ensure_collection_matching_points(new_collection, sample):
        return False
    moved = []
    for p in points:
        payload = dict(p.get("payload") or {})
        payload.update(payload_updates)
        moved.append({"id": p["id"], "vector": p.get("vector"), "payload": payload})
    if not upsert_raw_points(new_collection, moved):
        return False
    return delete_points_by_filter(old_collection, points_filter)


def reconcile_lifecycle(current_by_hash, scope_root, base_collection, docs_root, tracking_dir=None):
    """Sync tracking, payload paths, and Qdrant points with the files on disk.

    current_by_hash: {file_content_hash: set(filepaths currently on disk)}
    - removed file (or no paths left for a duplicate): delete its points,
      tracking entries, dedup entries, and clear the query cache.
    - renamed file or removed duplicate alias: update filepath/paths payload
      (and move collection when the top-level folder changed) with no new
      embeddings.
    - only entries whose stored paths are under scope_root are touched, so
      ingesting one subfolder never deletes documents from another folder.
    """
    tracking_dir = tracking_dir or _tracking_dir()
    summary = {"updated": 0, "moved": 0, "deleted": 0, "cache_cleared": False}
    if not os.path.isdir(tracking_dir):
        return summary

    entries = []
    for name in sorted(os.listdir(tracking_dir)):
        if not name.endswith(".json"):
            continue
        file_hash = name[:-5]
        entry = load_tracking_entry(file_hash, tracking_dir)
        if not entry:
            continue
        old_paths = entry.get("paths") or []
        if not any(_is_under(p, scope_root) for p in old_paths):
            continue
        entry["_hash_file"] = file_hash
        entries.append(entry)

    groups = {}
    for entry in entries:
        points_hash = entry.get("points_hash") or entry.get("_hash_file")
        groups.setdefault(points_hash, []).append(entry)

    changed = False
    for points_hash, group in groups.items():
        old_paths = sorted({p for e in group for p in (e.get("paths") or [])})
        primary = next((e for e in group if e.get("_hash_file") == points_hash), group[0])
        old_primary = primary.get("file") or (primary.get("paths") or old_paths or [""])[0]
        old_collection = primary.get("collection") or collection_for_path(old_primary, docs_root, base_collection)

        current_paths = sorted({
            p for e in group
            for p in current_by_hash.get(e.get("_hash_file"), set())
        })

        points_filter = document_points_filter(points_hash, old_paths)

        if not current_paths:
            delete_points_by_filter(old_collection, points_filter)
            for e in group:
                try:
                    os.remove(_tracking_file(e["_hash_file"], tracking_dir))
                except FileNotFoundError:
                    pass
            remove_doc_by_paths(old_paths)
            summary["deleted"] += 1
            changed = True
            continue

        new_primary = old_primary if old_primary in current_paths else current_paths[0]
        new_collection = collection_for_path(new_primary, docs_root, base_collection)
        new_payload = {
            "filepath": new_primary,
            "filename": os.path.basename(new_primary),
            "paths": current_paths,
        }
        payload_changed = sorted(primary.get("payload_paths") or []) != current_paths

        if new_collection != old_collection:
            if move_document_points(old_collection, new_collection, points_filter, new_payload):
                summary["moved"] += 1
                changed = True
        elif payload_changed:
            set_payload_by_filter(old_collection, points_filter, new_payload)
            summary["updated"] += 1
            changed = True

        for e in group:
            own_paths = sorted(current_by_hash.get(e.get("_hash_file"), set()))
            if not own_paths:
                try:
                    os.remove(_tracking_file(e["_hash_file"], tracking_dir))
                except FileNotFoundError:
                    pass
                continue
            e["paths"] = own_paths
            e["file"] = e.get("file") if e.get("file") in own_paths else own_paths[0]
            e["payload_paths"] = current_paths
            e["collection"] = new_collection
            _write_tracking_entry(e["_hash_file"], e, tracking_dir)

        if new_collection != old_collection or payload_changed:
            sync_doc_paths(old_paths, current_paths, new_primary, os.path.basename(new_primary))

    if changed:
        summary["cache_cleared"] = clear_query_cache()
    return summary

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
    file_hash = get_file_hash(file_path)

    # title: path relative to the documents root, when resolvable - carries
    # parent folder names (property/tenant identity, etc.) into the title.
    # Falls back to the bare filename for files outside docs_root or when
    # DOCUMENTS_DIR isn't set up as an ancestor (e.g. one-off --url ingests).
    docs_root = os.environ.get("DOCUMENTS_DIR", "./documents")
    rel_path = os.path.relpath(os.path.abspath(file_path), os.path.abspath(docs_root))
    if rel_path.startswith(".."):
        rel_path = filename
    rel_path = sanitize_fs_text(rel_path)

    # Check if already processed (same file content hash)
    if not force and is_file_processed(file_path, file_hash=file_hash):
        return {"status": "skipped", "filename": filename, "reason": "already processed",
                "hash": file_hash, "filepath": file_path_display}
    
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
        return {"status": "error", "filename": filename, "error": error,
                "hash": file_hash, "filepath": file_path_display,
                "ocr": parse_meta.get("ocr_used", False),
                "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False)}
    
    # dedup: Document-level dedup - check if same text content already ingested.
    # CDC 4.4: an identical copy is indexed once; its path is kept as alias of
    # the already indexed document (payload paths + tracking entry).
    doc_dedup_enabled = os.environ.get("DOC_DEDUP_ENABLED", "true").lower() == "true"
    if doc_dedup_enabled and not force:
        dup_entry = find_duplicate_doc(text)
        if dup_entry:
            primary_hash = dup_entry.get("file_hash")
            if primary_hash:
                _write_alias_tracking(file_hash, file_path_display, primary_hash,
                                      collection_name, get_doc_content_hash(text))
                add_doc_alias(text, file_path_display)
            return {
                "status": "skipped",
                "filename": filename,
                "reason": f"duplicate content (same as {dup_entry.get('filename', 'unknown')})",
                "hash": file_hash,
                "filepath": file_path_display,
                "points_hash": primary_hash,
            }

    # CDC 4.4: near-duplicates are reported, never removed automatically.
    near_duplicate_of = None
    if doc_dedup_enabled:
        near = find_near_duplicate(text)
        if near:
            near_duplicate_of = near[0]
    
    # Chunk text. page: page-aligned chunking never merges content across a
    # page boundary and tags each chunk with page_number (requires the parser
    # to have inserted page markers, i.e. PAGE_ALIGNED_CHUNKING_ENABLED=true -
    # falls back to plain smart_chunk() output otherwise, see smart_chunker.py).
    parent_enabled = os.environ.get("PARENT_CHUNKING_ENABLED", "false").lower() == "true"
    parent_max_chars = _int_env("PARENT_MAX_CHARS", 4000)
    chunker = smart_chunk_paginated if page_aligned_chunking_enabled() else smart_chunk
    chunks = chunker(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=_int_env("MIN_CHUNK_SIZE", 100),
        max_chunk_size=_int_env("MAX_CHUNK_SIZE", 1200),
        enable_parents=parent_enabled,
        parent_max_chars=parent_max_chars,
    )
    
    if not chunks:
        return {"status": "empty", "filename": filename, "hash": file_hash,
                "filepath": file_path_display,
                "ocr": parse_meta.get("ocr_used", False),
                "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False)}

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
    
    # CDC 4.4 versions and provenance recorded on every passage
    parser_version = get_parser_version()
    chunker_version = _chunker_version(chunk_size, chunk_overlap)
    embedding_model = _embedding_model_name()
    payload_paths = [file_path_display]

    # Prepare points for Qdrant. Use a 60-bit file hash (15 hex chars): it
    # leaves headroom for the +chunk_index offset below while making cross-file
    # id collisions negligible. The old 8-hex/32-bit id collided within tens of
    # thousands of files (two files could silently overwrite each other's points).
    base_id = int(hashlib.md5(file_path_display.encode("utf-8")).hexdigest()[:15], 16)
    
    if sparse_enabled and sparse_embeddings:
        # Hybrid points with named vectors (hybrid)
        sparse_model = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
        points = []
        for i, (chunk, dense_emb, sparse_emb) in enumerate(zip(chunks, dense_embeddings, sparse_embeddings)):
            point_id = base_id + i
            points.append({
                "id": point_id,
                "dense_vector": dense_emb,
                "sparse_vector": sparse_emb,
                "payload": _build_payload(chunk, i, filename, file_path_display, payload_paths,
                                          file_hash, parser_version, chunker_version,
                                          embedding_model, sparse_model=sparse_model),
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
                "payload": _build_payload(chunk, i, filename, file_path_display, payload_paths,
                                          file_hash, parser_version, chunker_version,
                                          embedding_model),
            })

        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_points(qdrant_host, collection_name, points, batch_size)
    
    if not success:
        return {"status": "error", "filename": filename, "error": "Upload failed",
                "hash": file_hash, "filepath": file_path_display}

    # Remove any stale chunks left over from a previous, longer version of this
    # file. Re-ingesting a shortened document overwrites indices 0..N-1 by id
    # but would otherwise orphan the old tail (index >= N).
    delete_orphan_chunks(collection_name, file_path_display, len(chunks))

    # Mark as processed (versions and provenance recorded in tracking)
    doc_hash = get_doc_content_hash(text)
    sparse_model = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1") if sparse_embeddings else None
    mark_file_processed(file_path, {
        "chunks": len(chunks),
        "parser": "unstructured",
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "embedding_model": embedding_model,
        "dimension": dimension,
        "sparse_enabled": sparse_enabled and sparse_embeddings is not None,
        "sparse_model": sparse_model,
    }, file_hash=file_hash, collection=collection_name, doc_hash=doc_hash)
    
    # dedup: Mark document content as ingested for dedup (keeps alias paths)
    if doc_dedup_enabled:
        mark_doc_ingested(text, filename, file_path_display, file_hash=file_hash)
    
    return {
        "status": "success",
        "filename": filename,
        "chunks": len(chunks),
        "chars": len(text),
        "sparse": sparse_embeddings is not None,
        "hash": file_hash,
        "filepath": file_path_display,
        "near_duplicate_of": near_duplicate_of,
        "ocr": parse_meta.get("ocr_used", False),
        "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False),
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
    results = {"success": 0, "skipped": 0, "errors": 0, "files": [],
               "ocr_files": 0, "ocr_low_confidence": 0}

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

        if result.get("near_duplicate_of"):
            print(f"    [near-duplicate of {result['near_duplicate_of']}] (kept)")
        if result.get("ocr"):
            results["ocr_files"] += 1
            if result.get("ocr_low_confidence"):
                results["ocr_low_confidence"] += 1

    # CDC 4.4 file-level lifecycle sync: deleted/renamed/duplicate paths.
    current_by_hash = {}
    for r in results["files"]:
        h = r.get("hash")
        fp = r.get("filepath")
        if h and fp:
            current_by_hash.setdefault(h, set()).add(fp)
    results["lifecycle"] = reconcile_lifecycle(
        current_by_hash, scope_root=docs_dir,
        base_collection=collection_name, docs_root=collection_root,
    )
    lifecycle = results["lifecycle"]
    if lifecycle.get("deleted") or lifecycle.get("updated") or lifecycle.get("moved"):
        print(f"\nLifecycle sync: {lifecycle['updated']} path update(s), "
              f"{lifecycle['moved']} collection move(s), "
              f"{lifecycle['deleted']} deletion(s)")

    # CDC 4.4: failed/empty files listed with their reason (can be retried).
    failed = [r for r in results["files"] if r["status"] == "error"]
    if failed:
        print("\nFiles to retry (extraction failed):")
        for r in failed:
            print(f"  {r['filename']}: {r.get('error', 'unknown')}")

    # CDC 4.4: OCR files counted separately, low-confidence OCR listed.
    if results["ocr_files"]:
        print(f"\nOCR files: {results['ocr_files']} "
              f"(low confidence: {results['ocr_low_confidence']})")
        for r in results["files"]:
            if r.get("ocr") and r.get("ocr_low_confidence"):
                chars = r.get("chars", 0)
                print(f"  {r['filename']}: low-confidence OCR ({chars} chars)")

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
        tracking_dir = _tracking_dir()
        if os.path.exists(tracking_dir):
            shutil.rmtree(tracking_dir)
            os.makedirs(tracking_dir)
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
