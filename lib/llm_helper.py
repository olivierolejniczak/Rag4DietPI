"""LLM generation helper - client HTTP OpenAI-compatible (llama-swap + llama.cpp).

Le backend est llama-swap, qui expose une API OpenAI-compatible sur l'ancien
port d'Ollama (compatibilite conservee). Le modele est choisi selon le tier
actif (quick/default/deep) via config.env : LLM_MODEL_QUICK / _DEFAULT / _DEEP.
Les embeddings passent en priorite par FastEmbed ; llama-swap (/v1/embeddings)
n'est qu'un repli et doit rester dans le meme espace vectoriel que l'index
(rag-embed sert le meme modele que FASTEMBED_MODEL, ex. multilingual-e5-large
1024-d, avec le prefixe de requete RAH_QUERY_PREFIX).
"""
import os
import sys
import requests
import time
from typing import Any, Dict, Optional

# response_format : objet OpenAI-compatible (json_schema/json_object) serialise
# tel quel dans le payload JSON -> toujours un dict.
ResponseFormat = Dict[str, Any]

# Suivi de debug des appels LLM et embeddings
_debug_info = {
    "llm_model": None,
    "llm_calls": 0,
    "llm_total_time": 0,
    "embedding_model": None,
    "embedding_calls": 0,
    "embedding_total_time": 0,
}

def get_debug_info():
    """Renvoie les infos de debug sur l'usage LLM/embedding"""
    return _debug_info.copy()

def reset_debug_info():
    """Remet a zero les compteurs de debug"""
    global _debug_info
    _debug_info = {
        "llm_model": None,
        "llm_calls": 0,
        "llm_total_time": 0,
        "embedding_model": None,
        "embedding_calls": 0,
        "embedding_total_time": 0,
    }

def _int_env(key, default):
    """int() d'une variable d'env, tolerant a une valeur absente/vide/invalide."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _float_env(key, default):
    """float() d'une variable d'env, tolerant a une valeur absente/vide/invalide."""
    try:
        return float(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return float(default)

def _resolve_model():
    """Nom du modele llama-swap selon le tier actif (pilote par config.env)."""
    mode = os.environ.get("QUERY_MODE_ACTIVE",
                          os.environ.get("QUERY_MODE_DEFAULT", "default"))
    if mode in ("quick", "ultrafast", "fast"):
        key = "LLM_MODEL_QUICK"
    elif mode in ("deep", "research", "comprehensive"):
        key = "LLM_MODEL_DEEP"
    else:
        key = "LLM_MODEL_DEFAULT"
    # Repli sur l'ancien LLM_MODEL unique si le mapping de tier n'est pas defini.
    return os.environ.get(key) or os.environ.get("LLM_MODEL", "rag-default")

def get_config():
    return {
        "api_base": os.environ.get("LLM_API_BASE", "http://127.0.0.1:11434/v1"),
        "llm_model": _resolve_model(),
        "embed_model": os.environ.get("LLM_EMBED_MODEL", "rag-embed"),
        "timeout_default": _int_env("LLM_TIMEOUT_OVERRIDE", _int_env("LLM_TIMEOUT_DEFAULT", 180)),
        "timeout_ultrafast": _int_env("LLM_TIMEOUT_ULTRAFAST", 90),
        "timeout_full": _int_env("LLM_TIMEOUT_FULL", 0),
        # 1er appel apres un swap : chargement du modele (30-120 s sur CPU).
        "first_call_timeout": _int_env("LLM_FIRST_CALL_TIMEOUT", 180),
        "retries": _int_env("LLM_RETRIES", 2),
        "temperature": _float_env("TEMPERATURE", 0.2),
    }

def llm_generate(prompt, max_tokens=500, timeout=None, temperature=None,
                 response_format: Optional[ResponseFormat] = None,
                 model_override: Optional[str] = None):
    """Genere du texte via l'API OpenAI-compatible (/v1/chat/completions).

    response_format (optionnel) : objet OpenAI-compatible (ex. json_schema),
    serialise tel quel dans le payload JSON envoye a llama-server -> c'est
    forcement un dict (pas un modele Pydantic). Ignore par les backends qui ne
    le supportent pas.

    model_override (optionnel) : force un modele llama-swap precis (ex.
    "rag-quick") au lieu du tier actif - utilise par les etapes d'ingestion
    (contextual retrieval) qui doivent rester sur le palier le moins cher
    quel que soit le QUERY_MODE_ACTIVE courant.
    """
    global _debug_info
    config = get_config()
    if model_override:
        config["llm_model"] = model_override

    _debug_info["llm_model"] = config["llm_model"]
    _debug_info["llm_calls"] += 1

    if timeout is None:
        timeout = config["timeout_default"]
    if temperature is None:
        temperature = config["temperature"]

    # On releve le timeout au plancher first_call_timeout pour absorber le cout
    # de chargement du modele apres un hot-swap (sauf timeout illimite = 0).
    if timeout == 0:
        req_timeout = None
    else:
        req_timeout = max(timeout, config["first_call_timeout"])

    url = config["api_base"].rstrip("/") + "/chat/completions"
    payload = {
        "model": config["llm_model"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    # Sortie structuree native (llama-server) : force un JSON conforme au schema,
    # sans dependance externe. Simplement ignore par un backend qui ne gere pas
    # response_format.
    if response_format is not None:
        payload["response_format"] = response_format

    start = time.time()
    reason = "unknown error"
    for attempt in range(config["retries"] + 1):
        try:
            resp = requests.post(url, json=payload, timeout=req_timeout)
            if resp.status_code == 200:
                _debug_info["llm_total_time"] += time.time() - start
                choices = resp.json().get("choices", [])
                if choices:
                    return (choices[0].get("message", {}).get("content") or "").strip()
                reason = "backend returned no choices"
                break
            # 502/503 : modele en cours de chargement -> on retente avec backoff.
            if resp.status_code in (502, 503) and attempt < config["retries"]:
                time.sleep(2 * (attempt + 1))
                continue
            reason = f"HTTP {resp.status_code}: {resp.text[:200]}"
            break
        except requests.exceptions.Timeout:
            reason = (f"timed out after {req_timeout}s "
                      "(raise LLM_TIMEOUT_* or use a lighter --mode)")
            break
        except requests.exceptions.RequestException as e:
            reason = f"request failed: {e}"
            if attempt < config["retries"]:
                time.sleep(2 * (attempt + 1))
                continue
            break
    _debug_info["llm_total_time"] += time.time() - start
    print(f"[LLM] generation failed ({config['llm_model']}): {reason}",
          file=sys.stderr)
    return None

def llm_generate_fast(prompt, max_tokens=100):
    """Generation rapide pour classification/enrichissement."""
    config = get_config()
    timeout = min(30, config["timeout_ultrafast"])
    return llm_generate(prompt, max_tokens, timeout, temperature=0.1)

def get_embedding(text, timeout=60, is_query=True):
    """Vecteur d'embedding - FastEmbed prioritaire, llama-swap en repli."""
    global _debug_info
    config = get_config()

    _debug_info["embedding_calls"] += 1
    start = time.time()

    fastembed_enabled = os.environ.get("FEATURE_FASTEMBED_ENABLED", "true") == "true"
    if fastembed_enabled:
        try:
            from embedding_helper import get_embedding as fe_embed, is_fastembed_available
            if is_fastembed_available():
                embedding = fe_embed(text[:8000])
                if embedding:
                    _debug_info["embedding_model"] = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
                    _debug_info["embedding_total_time"] += time.time() - start
                    return embedding
        except ImportError:
            pass

    # Repli llama-swap (/v1/embeddings). rag-embed doit servir le meme modele
    # que FASTEMBED_MODEL pour rester dans l'espace vectoriel de l'index.
    # Rejeter un vecteur de mauvaise dimension evite une recherche corrompue
    # si l'index utilise un autre modele.
    _debug_info["embedding_model"] = config["embed_model"]
    req_timeout = None if timeout == 0 else timeout
    url = config["api_base"].rstrip("/") + "/embeddings"
    _text = text[:2000]
    _q = os.environ.get("RAH_QUERY_PREFIX", "")
    if _q and not _text.startswith(_q):
        _text = _q + _text
    try:
        resp = requests.post(
            url,
            json={"model": config["embed_model"], "input": _text},
            timeout=req_timeout
        )
        _debug_info["embedding_total_time"] += time.time() - start
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            if data:
                vector = data[0].get("embedding", [])
                expected_dim = int(os.environ.get("EMBEDDING_DIMENSION", "0") or 0)
                if expected_dim and vector and len(vector) != expected_dim:
                    print(
                        f"[LLM] Fallback embedding dimension {len(vector)} does not match "
                        f"EMBEDDING_DIMENSION={expected_dim}; ignored",
                        file=sys.stderr
                    )
                    return []
                return vector
        return []
    except Exception:
        _debug_info["embedding_total_time"] += time.time() - start
        return []
