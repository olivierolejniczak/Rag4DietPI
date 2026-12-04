"""SparseEmbed helper module for sparse vector generation

Feature: SPARSE_EMBED_ENABLED
Introduced: hybrid
Lifecycle: ACTIVE

Provides sparse embedding generation using FastEmbed SparseTextEmbedding.
Supports Qdrant/bm25, SPLADE, and BM42 models.
"""

import os

_sparse_model = None
_sparse_model_name = None

def is_sparse_embed_available():
    """Check if SparseTextEmbedding is available"""
    try:
        from fastembed import SparseTextEmbedding
        return True
    except ImportError:
        return False

def get_sparse_embedding(text, model_name=None):
    """Get sparse embedding for text
    
    Args:
        text: Text to embed
        model_name: Sparse model name (default from env)
    
    Returns:
        dict: {"indices": [...], "values": [...]} or None if unavailable
    """
    global _sparse_model, _sparse_model_name
    
    if not is_sparse_embed_available():
        return None
    
    if model_name is None:
        model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    
    # Lazy load model
    if _sparse_model is None or _sparse_model_name != model_name:
        from fastembed import SparseTextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        _sparse_model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _sparse_model_name = model_name
    
    try:
        # Generate sparse embedding
        embeddings = list(_sparse_model.embed([text]))
        if embeddings:
            sparse = embeddings[0]
            return {
                "indices": sparse.indices.tolist(),
                "values": sparse.values.tolist(),
            }
    except Exception as e:
        pass
    
    return None

def get_sparse_embeddings_batch(texts, model_name=None, batch_size=32):
    """Get sparse embeddings for multiple texts
    
    Args:
        texts: List of texts to embed
        model_name: Sparse model name
        batch_size: Batch size for processing
    
    Returns:
        list: List of {"indices": [...], "values": [...]} dicts
    """
    global _sparse_model, _sparse_model_name
    
    if not is_sparse_embed_available():
        return [None] * len(texts)
    
    if model_name is None:
        model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    
    if _sparse_model is None or _sparse_model_name != model_name:
        from fastembed import SparseTextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        _sparse_model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _sparse_model_name = model_name
    
    try:
        embeddings = list(_sparse_model.embed(texts, batch_size=batch_size))
        return [
            {"indices": e.indices.tolist(), "values": e.values.tolist()}
            for e in embeddings
        ]
    except Exception as e:
        return [None] * len(texts)

def get_sparse_model_info():
    """Get information about the sparse model
    
    Returns:
        dict: Model info or None
    """
    model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    return {
        "model": model_name,
        "available": is_sparse_embed_available(),
    }
