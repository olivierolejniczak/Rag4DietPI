"""Qdrant hybrid search helper module

Feature: SPARSE_EMBED_ENABLED
Introduced: hybrid
Lifecycle: ACTIVE

Extends qdrant_client_helper with named vectors support for hybrid search.
Collection schema: {"dense": VectorParams, "sparse": SparseVectorParams}
"""

import os
import requests

from qdrant_client_helper import get_client, is_client_available, get_client_mode

def _get_hybrid_config():
    """Get hybrid search configuration"""
    dimension = os.environ.get("EMBEDDING_DIMENSION", "").strip()
    if not dimension:
        try:
            from embedding_helper import get_embedding_dimension
            dimension = str(get_embedding_dimension())
        except Exception:
            dimension = "768"
    return {
        "host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "collection": os.environ.get("COLLECTION_NAME", "documents"),
        "dense_name": os.environ.get("DENSE_VECTOR_NAME", "dense"),
        "sparse_name": os.environ.get("SPARSE_VECTOR_NAME", "sparse"),
        "sparse_enabled": os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true",
        "dimension": int(dimension),
        "batch_size": int(os.environ.get("QDRANT_BATCH_SIZE", "100")),
    }

def delete_collection_client(collection_name):
    """Delete collection using QdrantClient
    
    Args:
        collection_name: Collection name
    
    Returns:
        bool: True if deleted or didn't exist
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        client.delete_collection(collection_name)
        return True
    except Exception:
        return True  # Collection might not exist

def delete_collection_http(qdrant_host, collection_name):
    """Delete collection via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}"
    try:
        resp = requests.delete(url, timeout=30)
        return resp.status_code in [200, 404]
    except Exception:
        return False

def delete_collection(collection_name):
    """Delete collection with client fallback to HTTP"""
    config = _get_hybrid_config()
    
    if delete_collection_client(collection_name):
        return True
    return delete_collection_http(config["host"], collection_name)

def ensure_hybrid_collection_client(collection_name, dimension, dense_name, sparse_name):
    """Create collection with named vectors using QdrantClient
    
    Args:
        collection_name: Collection name
        dimension: Dense vector dimension
        dense_name: Name for dense vectors
        sparse_name: Name for sparse vectors
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import Distance, VectorParams, SparseVectorParams
        
        # Check if exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            return True
        
        # Create collection with named vectors
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                dense_name: VectorParams(
                    size=dimension,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                sparse_name: SparseVectorParams(),
            },
        )
        return True
        
    except Exception as e:
        print(f"  [WARN] Hybrid collection creation failed: {e}")
        return False

def ensure_hybrid_collection_http(qdrant_host, collection_name, dimension, dense_name, sparse_name):
    """Create collection with named vectors via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}"
    
    # Check if exists
    resp = requests.get(url, timeout=30)
    if resp.status_code == 200:
        return True
    
    # Create collection with named vectors
    payload = {
        "vectors": {
            dense_name: {
                "size": dimension,
                "distance": "Cosine"
            }
        },
        "sparse_vectors": {
            sparse_name: {}
        }
    }
    resp = requests.put(url, json=payload, timeout=30)
    return resp.status_code == 200

def ensure_hybrid_collection(collection_name=None):
    """Create hybrid collection with dense + sparse vectors
    
    Args:
        collection_name: Collection name (default from env)
    
    Returns:
        bool: True if successful
    """
    config = _get_hybrid_config()
    
    if collection_name is None:
        collection_name = config["collection"]
    
    # Try client first
    if ensure_hybrid_collection_client(
        collection_name, 
        config["dimension"],
        config["dense_name"],
        config["sparse_name"]
    ):
        return True
    
    # Fallback to HTTP
    return ensure_hybrid_collection_http(
        config["host"],
        collection_name,
        config["dimension"],
        config["dense_name"],
        config["sparse_name"]
    )

def upload_hybrid_points_client(collection_name, points, dense_name, sparse_name, batch_size=100):
    """Upload points with named vectors using QdrantClient
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, dense_vector, sparse_vector, payload
        dense_name: Name for dense vectors
        sparse_name: Name for sparse vectors
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import PointStruct, SparseVector
        
        # Convert to PointStruct objects with named vectors
        point_structs = []
        for p in points:
            vectors = {
                dense_name: p["dense_vector"],
            }
            
            # Add sparse vector if present
            if p.get("sparse_vector"):
                sv = p["sparse_vector"]
                vectors[sparse_name] = SparseVector(
                    indices=sv["indices"],
                    values=sv["values"],
                )
            
            point_structs.append(PointStruct(
                id=p["id"],
                vector=vectors,
                payload=p.get("payload", {}),
            ))
        
        # Upload in batches
        for i in range(0, len(point_structs), batch_size):
            batch = point_structs[i:i + batch_size]
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
        
        return True
        
    except Exception as e:
        print(f"  [WARN] Hybrid point upload failed: {e}")
        return False

def upload_hybrid_points_http(qdrant_host, collection_name, points, dense_name, sparse_name):
    """Upload points with named vectors via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}/points"
    
    # Format points for HTTP API
    http_points = []
    for p in points:
        vector = {
            dense_name: p["dense_vector"],
        }
        if p.get("sparse_vector"):
            vector[sparse_name] = p["sparse_vector"]
        
        http_points.append({
            "id": p["id"],
            "vector": vector,
            "payload": p.get("payload", {}),
        })
    
    payload = {"points": http_points}
    resp = requests.put(url, json=payload, params={"wait": "true"}, timeout=30)
    return resp.status_code == 200

def upload_hybrid_points(collection_name, points, batch_size=100):
    """Upload points with named vectors
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, dense_vector, sparse_vector, payload
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    config = _get_hybrid_config()
    
    # Try client first
    if upload_hybrid_points_client(
        collection_name, 
        points,
        config["dense_name"],
        config["sparse_name"],
        batch_size
    ):
        return True
    
    # Fallback to HTTP
    return upload_hybrid_points_http(
        config["host"],
        collection_name,
        points,
        config["dense_name"],
        config["sparse_name"]
    )

def get_hybrid_mode():
    """Get current hybrid search mode
    
    Returns:
        str: "native" (Qdrant RRF), "legacy" (Python RRF), or "dense-only"
    """
    config = _get_hybrid_config()
    
    if not config["sparse_enabled"]:
        return "dense-only"
    
    hybrid_mode = os.environ.get("HYBRID_SEARCH_MODE", "native")
    return hybrid_mode
