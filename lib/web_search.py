"""Web search using SearXNG (privacy-respecting)

Uses environment variables:
  SEARXNG_URL - SearXNG endpoint
  SEARXNG_TIMEOUT - Request timeout
  SEARXNG_MAX_RESULTS - Max results to return
  SEARXNG_ALLOWED_ENGINES - Comma-separated list of allowed engines
"""
import os
import requests

def search_web(query, max_results=None):
    """Search web using SearXNG with configured engines."""
    url = os.environ.get("SEARXNG_URL", "http://localhost:8085/search")
    timeout = int(os.environ.get("SEARXNG_TIMEOUT", "10"))
    
    if max_results is None:
        max_results = int(os.environ.get("SEARXNG_MAX_RESULTS", "5"))
    
    # Use configured engines or let SearXNG use its defaults
    engines = os.environ.get("SEARXNG_ALLOWED_ENGINES", "")
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    
    params = {
        "q": query,
        "format": "json",
        "language": "fr-FR",
        "safesearch": 0,
    }
    
    # Only add engines param if explicitly configured
    if engines and engines.strip():
        params["engines"] = engines
        if debug:
            engine_list = engines.split(",")
            print(f"  [WEB] SearXNG engines: {len(engine_list)} configured")
    else:
        if debug:
            print(f"  [WEB] SearXNG: no engines specified, using instance defaults")
    
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        
        if resp.status_code == 200:
            data = resp.json()
            results = []
            
            raw_count = len(data.get("results", []))
            if debug:
                print(f"  [WEB] Raw results from SearXNG: {raw_count}")
            
            for item in data.get("results", [])[:max_results]:
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "source": "web",
                    "engine": item.get("engine", "unknown"),
                })
            
            return results
        else:
            if debug:
                print(f"  [WEB] HTTP error: {resp.status_code}")
                try:
                    print(f"  [WEB] Response: {resp.text[:200]}")
                except Exception:
                    pass
    except Exception as e:
        debug = os.environ.get("DEBUG", "false").lower() == "true"
        if debug:
            print(f"  [WEB] Search error: {e}")
    
    return []
