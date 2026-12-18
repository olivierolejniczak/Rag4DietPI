"""FastEmbed embedding helper"""

import os
import warnings

_model = None
_model_name = None

def is_fastembed_available():
    """Check if FastEmbed is available and working"""
    try:
        from fastembed import TextEmbedding
        return True
    except ImportError:
        return False

def get_embedding(text, model_name=None):
    """Get embedding vector for text using FastEmbed
    
    Args:
        text: Text to embed
        model_name: FastEmbed model name (default from env)
    
    Returns:
        list: Embedding vector
    """
    global _model, _model_name
    
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    # Lazy load model
    if _model is None or _model_name != model_name:
        from fastembed import TextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        with warnings.catch_warnings():
            # fastembed >=0.6 defaults multilingual-e5-large to mean pooling.
            # That is the pooling the V2 index uses, so the warning is noise.
            warnings.filterwarnings("ignore", message=".*mean pooling.*", category=UserWarning)
            _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    # Generate embedding
    _q = os.environ.get("RAH_QUERY_PREFIX", "")  # e5-style prefix; idempotent so callers that already add it are unchanged
    embeddings = list(_model.embed([_q + text if _q and not text.startswith(_q) else text]))
    return embeddings[0].tolist()

def get_embeddings_batch(texts, model_name=None, batch_size=32):
    """Get embeddings for multiple texts
    
    Args:
        texts: List of texts to embed
        model_name: FastEmbed model name
        batch_size: Batch size for processing
    
    Returns:
        list: List of embedding vectors
    """
    global _model, _model_name
    
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    if _model is None or _model_name != model_name:
        from fastembed import TextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        with warnings.catch_warnings():
            # fastembed >=0.6 defaults multilingual-e5-large to mean pooling.
            # That is the pooling the V2 index uses, so the warning is noise.
            warnings.filterwarnings("ignore", message=".*mean pooling.*", category=UserWarning)
            _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    _p = os.environ.get("RAH_PASSAGE_PREFIX", "")
    embeddings = list(_model.embed([_p + t if _p and not t.startswith(_p) else t for t in texts], batch_size=batch_size))
    return [e.tolist() for e in embeddings]

def get_embedding_dimension(model_name=None):
    """Get embedding dimension for model"""
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    dimensions = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "intfloat/multilingual-e5-large": 1024,
    }
    return dimensions.get(model_name, 768)
