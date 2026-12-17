"""QdrantClient helper module for native gRPC operations

Feature: QDRANT_CLIENT_ENABLED
Introduced: client
Lifecycle: ACTIVE

Provides native QdrantClient operations with automatic HTTP fallback.
Used by both ingest and query modules.
"""

import os
import requests

# Global client instance
_client = None
_client_mode = None  # "grpc", "http", or None

def _get_config():
    """Get Qdrant configuration from environment"""
    return {
        "host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "grpc_port": int(os.environ.get("QDRANT_GRPC_PORT", "6334")),
        "collection": os.environ.get("COLLECTION_NAME", "documents"),
        "client_enabled": os.environ.get("QDRANT_CLIENT_ENABLED", "true").lower() == "true",
        "batch_size": int(os.environ.get("QDRANT_BATCH_SIZE", "100")),
    }

def check_collection_status(collection_name=None, expected_dim=None, expect_sparse=None):
    """Inspect a collection and report a precise, actionable status.

    Uses the HTTP API so it works even when qdrant-client is not installed.

    Returns:
        dict: {"status": ..., "detail": ...} where status is one of
              "ok", "missing", "unreachable", "dim_mismatch", "schema_mismatch".
    """
    config = _get_config()
    if collection_name is None:
        collection_name = config["collection"]

    url = f"{config['host']}/collections/{collection_name}"
    try:
        resp = requests.get(url, timeout=5)
    except Exception as e:
        return {"status": "unreachable", "detail": str(e)}

    if resp.status_code == 404:
        return {"status": "missing", "detail": f"collection '{collection_name}' does not exist"}
    if resp.status_code != 200:
        return {"status": "unreachable", "detail": f"HTTP {resp.status_code}"}

    try:
        params = resp.json()["result"]["config"]["params"]
    except Exception as e:
        return {"status": "unreachable", "detail": f"unexpected response: {e}"}

    vectors = params.get("vectors", {}) or {}
    sparse_vectors = params.get("sparse_vectors", {}) or {}
    dense_name = os.environ.get("DENSE_VECTOR_NAME", "dense")

    # A hybrid collection exposes named vectors ({name: {size,...}}); a
    # dense-only collection exposes a flat {size, distance} object.
    if isinstance(vectors, dict) and "size" in vectors:
        actual_dim = vectors.get("size")
        has_named = False
    else:
        has_named = True
        dv = vectors.get(dense_name) if isinstance(vectors, dict) else None
        actual_dim = dv.get("size") if isinstance(dv, dict) else None

    has_sparse = bool(sparse_vectors)

    if expect_sparse is not None:
        if expect_sparse and not (has_named and has_sparse):
            return {"status": "schema_mismatch",
                    "detail": "existing collection is dense-only but sparse hybrid is enabled "
                              "(recreate with: ./ingest.sh --recreate)"}
        if not expect_sparse and has_named:
            return {"status": "schema_mismatch",
                    "detail": "existing collection uses hybrid named vectors but sparse is disabled "
                              "(recreate with: ./ingest.sh --recreate)"}

    if expected_dim is not None and actual_dim is not None and int(actual_dim) != int(expected_dim):
        return {"status": "dim_mismatch",
                "detail": f"existing collection dimension {actual_dim} != model dimension "
                          f"{expected_dim} (recreate with: ./ingest.sh --recreate)"}

    return {"status": "ok", "detail": f"dim={actual_dim}, sparse={has_sparse}"}

def delete_orphan_chunks(collection_name, file_path, keep_count):
    """Delete stale points for a file whose chunk_index >= keep_count.

    When a document is re-ingested with fewer chunks than a previous version,
    the old higher-index points would otherwise remain as orphaned, searchable
    stale data. Deleting only the tail (index >= keep_count) is safe: the chunks
    we re-upsert (index 0..keep_count-1) are overwritten by id, so this never
    removes current content even if it runs after a partial upload.

    Returns True on success (or when there is nothing to delete).
    """
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/delete"
    payload = {
        "filter": {
            "must": [
                {"key": "filepath", "match": {"value": file_path}},
                {"key": "chunk_index", "range": {"gte": keep_count}},
            ]
        }
    }
    try:
        resp = requests.post(url, json=payload, params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False

def document_points_filter(content_hash=None, filepaths=None):
    """Filter matching one document's points.

    New points carry content_hash. Legacy points do not, so they are matched
    by their old filepath only when content_hash is empty - never by filepath
    alone, or deleting an old version would also delete the new points that
    reuse the same filepath.
    """
    clauses = []
    if content_hash:
        clauses.append({"key": "content_hash", "match": {"value": content_hash}})
    for fp in (filepaths or []):
        clauses.append({"must": [
            {"key": "filepath", "match": {"value": fp}},
            {"is_empty": {"key": "content_hash"}},
        ]})
    if not clauses:
        return None
    if len(clauses) == 1:
        return {"must": [clauses[0]]}
    return {"should": clauses}


def set_payload_by_filter(collection_name, points_filter, payload):
    """Overwrite payload fields on all points matching a filter."""
    if not points_filter:
        return False
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/payload"
    try:
        resp = requests.post(url, json={"payload": payload, "filter": points_filter},
                             params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def delete_points_by_filter(collection_name, points_filter):
    """Delete all points matching a filter."""
    if not points_filter:
        return False
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/delete"
    try:
        resp = requests.post(url, json={"filter": points_filter},
                             params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def scroll_points_by_filter(collection_name, points_filter, limit=256):
    """Return all points matching a filter with payload and vectors, or None on error."""
    if not points_filter:
        return None
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/scroll"
    points = []
    offset = None
    while True:
        body = {"filter": points_filter, "limit": limit, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        try:
            resp = requests.post(url, json=body, timeout=30)
        except Exception:
            return None
        if resp.status_code != 200:
            return None
        result = resp.json().get("result", {}) or {}
        points.extend(result.get("points", []))
        offset = result.get("next_page_offset")
        if not offset:
            break
    return points


def upsert_raw_points(collection_name, points, batch_size=100):
    """Upsert already-built points (id, vector, payload), keeping vectors as-is."""
    if not points:
        return True
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points"
    try:
        for i in range(0, len(points), batch_size):
            resp = requests.put(url, json={"points": points[i:i + batch_size]},
                                params={"wait": "true"}, timeout=60)
            if resp.status_code != 200:
                return False
        return True
    except Exception:
        return False


def ensure_collection_matching_points(collection_name, sample_vector):
    """Create a collection with the same vector schema as an existing point."""
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}"
    try:
        if requests.get(url, timeout=10).status_code == 200:
            return True
    except Exception:
        return False

    if isinstance(sample_vector, dict):
        dense_name = os.environ.get("DENSE_VECTOR_NAME", "dense")
        sparse_name = os.environ.get("SPARSE_VECTOR_NAME", "sparse")
        dense_vec = sample_vector.get(dense_name)
        if dense_vec is None and sample_vector:
            dense_vec = next(iter(sample_vector.values()))
        size = len(dense_vec) if dense_vec is not None else int(os.environ.get("EMBEDDING_DIMENSION", "768"))
        body = {
            "vectors": {dense_name: {"size": size, "distance": "Cosine"}},
            "sparse_vectors": {sparse_name: {}},
        }
    else:
        body = {"vectors": {"size": len(sample_vector), "distance": "Cosine"}}

    try:
        resp = requests.put(url, json=body, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def is_client_available():
    """Check if qdrant-client is installed"""
    try:
        from qdrant_client import QdrantClient
        return True
    except ImportError:
        return False

def get_client():
    """Get or create QdrantClient instance
    
    Returns:
        tuple: (client, mode) where mode is "grpc" or None if unavailable
    """
    global _client, _client_mode
    
    config = _get_config()
    
    # Feature disabled
    if not config["client_enabled"]:
        return None, None
    
    # Already initialized
    if _client is not None:
        return _client, _client_mode
    
    # Try to create client
    if not is_client_available():
        _client_mode = None
        return None, None
    
    try:
        from qdrant_client import QdrantClient
        
        # Extract host from URL
        host = config["host"].replace("http://", "").replace("https://", "")
        if ":" in host:
            host = host.split(":")[0]
        
        # Create gRPC client
        _client = QdrantClient(
            host=host,
            grpc_port=config["grpc_port"],
            prefer_grpc=True,
            timeout=30,
            check_compatibility=False,
        )
        
        # Test connection
        _client.get_collections()
        _client_mode = "grpc"
        return _client, _client_mode
        
    except Exception as e:
        # gRPC failed, client unavailable
        _client = None
        _client_mode = None
        return None, None

def ensure_collection_client(collection_name, dimension):
    """Create collection using QdrantClient (legacy single-vector)
    
    Args:
        collection_name: Collection name
        dimension: Vector dimension
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import Distance, VectorParams
        
        # Check if exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            return True
        
        # Create collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE,
            ),
        )
        return True
        
    except Exception:
        return False

def upload_points_client(collection_name, points, batch_size=100):
    """Upload points using QdrantClient with batching
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, vector, payload
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import PointStruct
        
        # Convert to PointStruct objects
        point_structs = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p.get("payload", {}),
            )
            for p in points
        ]
        
        # Upload in batches
        for i in range(0, len(point_structs), batch_size):
            batch = point_structs[i:i + batch_size]
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
        
        return True
        
    except Exception:
        return False

def search_points_client(collection_name, query_vector, limit=5, score_threshold=None):
    """Search points using QdrantClient
    
    Args:
        collection_name: Collection name
        query_vector: Query embedding vector
        limit: Number of results
        score_threshold: Minimum score threshold
    
    Returns:
        list: List of result dicts with id, score, payload, or None if failed
    """
    client, mode = get_client()
    if client is None:
        return None
    
    try:
        results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
        )
        
        return [
            {
                "id": r.id,
                "score": r.score,
                "payload": r.payload,
            }
            for r in results
        ]
        
    except Exception:
        return None

def scroll_points_client(collection_name, limit=100, offset=None, with_payload=True, with_vectors=False):
    """Scroll through all points using QdrantClient
    
    Args:
        collection_name: Collection name
        limit: Number of results per scroll
        offset: Offset point ID
        with_payload: Include payload
        with_vectors: Include vectors
    
    Returns:
        tuple: (points_list, next_offset) or (None, None) if failed
    """
    client, mode = get_client()
    if client is None:
        return None, None
    
    try:
        results, next_offset = client.scroll(
            collection_name=collection_name,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )
        
        points = [
            {
                "id": r.id,
                "payload": r.payload if with_payload else None,
                "vector": r.vector if with_vectors else None,
            }
            for r in results
        ]
        
        return points, next_offset
        
    except Exception:
        return None, None

def get_collection_info_client(collection_name):
    """Get collection info using QdrantClient
    
    Args:
        collection_name: Collection name
    
    Returns:
        dict: Collection info or None if failed
    """
    client, mode = get_client()
    if client is None:
        return None
    
    try:
        info = client.get_collection(collection_name)
        return {
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value if hasattr(info.status, 'value') else str(info.status),
        }
        
    except Exception:
        return None

# HTTP Fallback Functions (legacy behavior)

def ensure_collection_http(qdrant_host, collection_name, dimension):
    """Create Qdrant collection via HTTP if not exists (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}"
    
    # Check if exists
    resp = requests.get(url, timeout=30)
    if resp.status_code == 200:
        return True
    
    # Create collection
    payload = {
        "vectors": {
            "size": dimension,
            "distance": "Cosine"
        }
    }
    resp = requests.put(url, json=payload, timeout=30)
    return resp.status_code == 200

def upload_points_http(qdrant_host, collection_name, points):
    """Upload points to Qdrant via HTTP (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}/points"
    payload = {"points": points}
    resp = requests.put(url, json=payload, params={"wait": "true"}, timeout=30)
    return resp.status_code == 200

def search_points_http(qdrant_host, collection_name, query_vector, limit=5, score_threshold=None):
    """Search points via HTTP (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}/points/search"
    payload = {
        "vector": query_vector,
        "limit": limit,
        "with_payload": True,
    }
    if score_threshold is not None:
        payload["score_threshold"] = score_threshold
    
    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        return None
    
    data = resp.json()
    return [
        {
            "id": r["id"],
            "score": r["score"],
            "payload": r.get("payload", {}),
        }
        for r in data.get("result", [])
    ]

# Unified Interface Functions

def ensure_collection(qdrant_host, collection_name, dimension):
    """Create collection with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        dimension: Vector dimension
    
    Returns:
        bool: True if successful
    """
    # Try client first
    if ensure_collection_client(collection_name, dimension):
        return True
    
    # Fallback to HTTP
    return ensure_collection_http(qdrant_host, collection_name, dimension)

def upload_points(qdrant_host, collection_name, points, batch_size=100):
    """Upload points with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        points: List of point dicts
        batch_size: Batch size for client uploads
    
    Returns:
        bool: True if successful
    """
    # Try client first
    if upload_points_client(collection_name, points, batch_size):
        return True
    
    # Fallback to HTTP
    return upload_points_http(qdrant_host, collection_name, points)

def search_points(qdrant_host, collection_name, query_vector, limit=5, score_threshold=None):
    """Search points with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        query_vector: Query embedding vector
        limit: Number of results
        score_threshold: Minimum score threshold
    
    Returns:
        list: List of result dicts or None if failed
    """
    # Try client first
    results = search_points_client(collection_name, query_vector, limit, score_threshold)
    if results is not None:
        return results
    
    # Fallback to HTTP
    return search_points_http(qdrant_host, collection_name, query_vector, limit, score_threshold)

def get_client_mode():
    """Get current client mode
    
    Returns:
        str: "grpc", "http", or "unavailable"
    """
    client, mode = get_client()
    if mode == "grpc":
        return "grpc"
    
    # Check if HTTP works
    config = _get_config()
    try:
        resp = requests.get(f"{config['host']}/collections", timeout=5)
        if resp.status_code == 200:
            return "http"
    except Exception:
        pass
    
    return "unavailable"
