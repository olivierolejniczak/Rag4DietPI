"""FastEmbed embedding helper"""

import os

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
        _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    # Generate embedding
    embeddings = list(_model.embed([text]))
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
        _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    embeddings = list(_model.embed(texts, batch_size=batch_size))
    return [e.tolist() for e in embeddings]

def get_embedding_dimension(model_name=None):
    """Get embedding dimension for model"""
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    # Known dimensions for common models (used when FastEmbed is not installed)
    dimensions = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "intfloat/multilingual-e5-small": 384,
        "intfloat/multilingual-e5-base": 768,
        "intfloat/multilingual-e5-large": 1024,
    }
    if model_name in dimensions:
        return dimensions[model_name]
    
    # Ask FastEmbed for the model's own dimension so any configured
    # FASTEMBED_MODEL resolves to its real vector size.
    try:
        from fastembed import TextEmbedding
        for model in TextEmbedding.list_supported_models():
            if model.get("model") == model_name and model.get("dim"):
                return int(model["dim"])
    except Exception:
        pass
    
    # Last resort: explicit env value, then the historical 768 default
    try:
        return int(os.environ.get("EMBEDDING_DIMENSION", ""))
    except (TypeError, ValueError):
        return 768
