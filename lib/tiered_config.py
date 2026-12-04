"""Tiered Query Configuration Module cache

Provides three performance tiers for query processing:
- Quick: Fast responses for simple queries (90s timeout, 3000 chars context)
- Default: Balanced performance (180s, 8000 chars)  
- Deep: Comprehensive research (600s, 15000 chars)

Feature: TIERED_PERFORMANCE
Introduced: cache
Lifecycle: ACTIVE
"""

import os


def get_tier_config():
    """Get configuration for the active tier
    
    Returns:
        dict: Tier configuration with mode, timeout, max_context, num_predict
    """
    mode = os.environ.get("QUERY_MODE_ACTIVE", 
                          os.environ.get("QUERY_MODE_DEFAULT", "default"))
    
    # Check for override from environment
    if os.environ.get("LLM_TIMEOUT_OVERRIDE"):
        return {
            "mode": mode,
            "timeout": int(os.environ.get("LLM_TIMEOUT_OVERRIDE")),
            "max_context": int(os.environ.get("MAX_CONTEXT_CHARS_OVERRIDE",
                              os.environ.get("MAX_CONTEXT_CHARS", "8000"))),
            "num_predict": int(os.environ.get("NUM_PREDICT_OVERRIDE",
                              os.environ.get("NUM_PREDICT_DEFAULT", "800"))),
        }
    
    # Select tier configuration
    if mode in ("quick", "ultrafast", "fast"):
        return {
            "mode": "quick",
            "timeout": int(os.environ.get("LLM_TIMEOUT_QUICK", "90")),
            "max_context": int(os.environ.get("MAX_CONTEXT_CHARS_QUICK", "3000")),
            "num_predict": int(os.environ.get("NUM_PREDICT_QUICK", "150")),
        }
    elif mode in ("deep", "research", "comprehensive"):
        return {
            "mode": "deep",
            "timeout": int(os.environ.get("LLM_TIMEOUT_DEEP", "600")),
            "max_context": int(os.environ.get("MAX_CONTEXT_CHARS_DEEP", "15000")),
            "num_predict": int(os.environ.get("NUM_PREDICT_DEEP", "2000")),
        }
    else:
        # Default tier
        return {
            "mode": "default",
            "timeout": int(os.environ.get("LLM_TIMEOUT_DEFAULT", "180")),
            "max_context": int(os.environ.get("MAX_CONTEXT_CHARS", "8000")),
            "num_predict": int(os.environ.get("NUM_PREDICT_DEFAULT", "800")),
        }


def apply_context_limit(chunks, max_chars=None):
    """Apply context character limit to chunks
    
    Args:
        chunks: List of chunk dicts with 'payload.text' or 'text'
        max_chars: Maximum total characters (default from tier config)
    
    Returns:
        list: Limited chunks that fit within max_chars
    """
    if max_chars is None:
        config = get_tier_config()
        max_chars = config["max_context"]
    
    limited_chunks = []
    current_size = 0
    
    for chunk in chunks:
        # Get text from chunk
        if isinstance(chunk, dict):
            if 'payload' in chunk and 'text' in chunk['payload']:
                chunk_text = chunk['payload']['text']
            elif 'text' in chunk:
                chunk_text = chunk['text']
            else:
                chunk_text = str(chunk)
        else:
            chunk_text = str(chunk)
        
        chunk_len = len(chunk_text)
        
        if current_size + chunk_len <= max_chars:
            limited_chunks.append(chunk)
            current_size += chunk_len
        else:
            # Truncate last chunk if partially acceptable
            remaining = max_chars - current_size
            if remaining > 100:  # Minimum 100 chars
                truncated = chunk.copy() if isinstance(chunk, dict) else {"text": chunk_text}
                if 'payload' in truncated and 'text' in truncated['payload']:
                    truncated['payload']['text'] = chunk_text[:remaining] + "..."
                elif 'text' in truncated:
                    truncated['text'] = chunk_text[:remaining] + "..."
                limited_chunks.append(truncated)
            break
    
    return limited_chunks


def get_tier_display():
    """Get display string for current tier
    
    Returns:
        str: Formatted tier info string
    """
    config = get_tier_config()
    return f"Mode: {config['mode']} | Timeout: {config['timeout']}s | Context: {config['max_context']} | Tokens: {config['num_predict']}"
