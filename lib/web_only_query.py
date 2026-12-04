"""Web-Only Query Module

Feature: WEB_ONLY_MODE
Introduced: web
Lifecycle: ACTIVE

Query using only web search (no RAG retrieval).
Useful for current events or topics not in indexed documents.

Usage: ./query.sh --web-only "your question"
       ./web-query.sh "your question"
"""

import os
import sys
import json
import requests
import time

def get_config():
    return {
        "searxng_url": os.environ.get("SEARXNG_URL", "http://localhost:8085/search"),
        "searxng_timeout": int(os.environ.get("SEARXNG_TIMEOUT", "15")),
        "max_results": int(os.environ.get("WEB_ONLY_MAX_RESULTS", "5")),
        "llm_timeout": int(os.environ.get("WEB_ONLY_TIMEOUT", "60")),
        "api_base": os.environ.get("LLM_API_BASE", "http://127.0.0.1:11434/v1"),
        "llm_model": os.environ.get("LLM_MODEL_DEFAULT", os.environ.get("LLM_MODEL", "rag-default")),
        "temperature": float(os.environ.get("TEMPERATURE", "0.2")),
        "num_predict": int(os.environ.get("NUM_PREDICT_DEFAULT", "800")),
        "verbose": os.environ.get("VERBOSE", "").lower() == "true",
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }

def search_web(query, config):
    try:
        params = {"q": query, "format": "json", "language": "fr-FR"}
        
        if config["verbose"]:
            print(f"[WEB] Searching: {query}", file=sys.stderr)
        
        resp = requests.get(config["searxng_url"], params=params, timeout=config["searxng_timeout"])
        
        if resp.status_code == 403:
            print("[WEB] Error: SearXNG JSON format disabled (403)", file=sys.stderr)
            return []
        
        if resp.status_code != 200:
            return []
        
        data = resp.json()
        results = data.get("results", [])[:config["max_results"]]
        
        if config["verbose"]:
            print(f"[WEB] Found {len(results)} results", file=sys.stderr)
        
        return results
    except Exception as e:
        if config["debug"]:
            print(f"[WEB] Error: {e}", file=sys.stderr)
        return []

def generate_answer(query, results, config):
    if not results:
        return "No web results found."
    
    context_parts = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "")[:500]
        context_parts.append(f"[{i}] {title}\nURL: {url}\n{content}\n")
    
    context = "\n".join(context_parts)
    
    prompt = f"""Based on the following web search results, answer the question.
Cite sources using [1], [2], etc.

Question: {query}

Web Results:
{context}

Answer:"""
    
    try:
        timeout = config["llm_timeout"]
        req_timeout = None if timeout == 0 else timeout
        
        resp = requests.post(
            config["api_base"].rstrip("/") + "/chat/completions",
            json={
                "model": config["llm_model"],
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": config["num_predict"],
                "temperature": config["temperature"],
                "stream": False
            },
            timeout=req_timeout
        )
        
        if resp.status_code == 200:
            _c = resp.json().get("choices", [])
            return (_c[0].get("message", {}).get("content") or "").strip() if _c else ""
        else:
            return f"LLM error: HTTP {resp.status_code}"
    except requests.exceptions.Timeout:
        return "LLM timeout - try increasing WEB_ONLY_TIMEOUT"
    except Exception as e:
        return f"LLM error: {e}"

def format_sources(results):
    if not results:
        return ""
    
    lines = ["\n\nSources:"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "Unknown")[:60]
        url = r.get("url", "")
        lines.append(f"  [{i}] {title}")
        lines.append(f"      {url}")
    
    return "\n".join(lines)

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 web_only_query.py 'your question'")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    config = get_config()
    
    results = search_web(query, config)
    answer = generate_answer(query, results, config)
    
    print(answer)
    if results:
        print(format_sources(results))

if __name__ == "__main__":
    main()
