"""Derive Qdrant collection names from folder structure.

One collection per top-level folder under the documents root: keeps
unrelated document sets isolated so a query against one set never
surfaces chunks from another. Files placed directly in the documents
root (no subfolder) use the base collection unchanged.
"""
import os
import re


def slugify(name):
    """Lowercase, replace runs of non-alphanumeric chars with a single underscore."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def collection_for_path(file_path, docs_root, base_collection):
    """Collection name for a file being ingested, derived from its top-level
    folder under docs_root."""
    try:
        rel = os.path.relpath(os.path.abspath(file_path), os.path.abspath(docs_root))
    except ValueError:
        return base_collection
    if rel.startswith(".."):
        return base_collection
    parts = rel.split(os.sep)
    if len(parts) <= 1:
        return base_collection
    return f"{base_collection}__{slugify(parts[0])}"


def collection_for_source(source_name, base_collection):
    """Collection name for an explicit query-side --source folder name."""
    if not source_name:
        return base_collection
    name = os.path.basename(os.path.normpath(source_name))
    return f"{base_collection}__{slugify(name)}"


def list_ingest_collections(client, base_collection):
    """All existing collections for this dataset: the base collection plus
    any per-folder collections derived from it. Falls back to just the base
    name if Qdrant can't be reached or has no collections yet."""
    try:
        names = [c.name for c in client.get_collections().collections]
    except Exception:
        return [base_collection]
    prefix = f"{base_collection}__"
    matches = [n for n in names if n == base_collection or n.startswith(prefix)]
    return matches or [base_collection]


def list_source_names(client, base_collection):
    """Valid --source values: the slug of each existing per-folder collection,
    with the shared base-collection prefix stripped. Excludes the base
    collection itself (files ingested directly at the documents root have no
    --source name)."""
    prefix = f"{base_collection}__"
    return sorted(
        name[len(prefix):]
        for name in list_ingest_collections(client, base_collection)
        if name.startswith(prefix)
    )


def list_folders(collection, docs_root, depth=None, host=None, page_size=256):
    """Enumerate the distinct sub-folders present in a collection.

    Deterministic: scrolls the stored payloads (no vector search) and derives
    each point's directory from its "filepath", relative to docs_root. Useful
    for surfacing entities encoded in the folder tree -- e.g. one
    "Contrat <Name>" sub-folder per tenant -- which loosely-phrased semantic
    queries miss.

    Args:
        collection: Qdrant collection to scan.
        docs_root: documents root; folders are reported relative to it.
        depth: if set, truncate each folder to this many path segments and
               aggregate (e.g. depth=3 collapses to "<root>/<property>/<contrat>").
        host: Qdrant HTTP base (defaults to QDRANT_HOST env).
        page_size: scroll page size.

    Returns:
        list: sorted (relative_dir, file_count) tuples, file_count = number of
              distinct files under that folder.
    """
    import requests
    host = host or os.environ.get("QDRANT_HOST", "http://localhost:6333")
    docs_root = os.path.abspath(docs_root)
    url = f"{host}/collections/{collection}/points/scroll"
    folders = {}
    offset = None
    while True:
        body = {"limit": page_size, "with_payload": ["filepath"], "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        try:
            resp = requests.post(url, json=body, timeout=15)
        except Exception:
            break
        if resp.status_code != 200:
            break
        result = resp.json().get("result", {})
        for pt in result.get("points", []):
            fp = (pt.get("payload") or {}).get("filepath")
            if not fp:
                continue
            rel_dir = os.path.dirname(os.path.relpath(fp, docs_root))
            if depth:
                rel_dir = os.sep.join(rel_dir.split(os.sep)[:depth])
            folders.setdefault(rel_dir, set()).add(fp)
        offset = result.get("next_page_offset")
        if not offset:
            break
    return sorted((d, len(files)) for d, files in folders.items())
