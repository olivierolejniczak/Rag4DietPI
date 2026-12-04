"""Query result caching"""
import os
import json
import hashlib
import time

class QueryCache:
    def __init__(self, cache_dir=None, ttl=3600):
        if cache_dir is None:
            cache_dir = os.environ.get("CACHE_DIR", "./cache")
        self.cache_dir = os.path.join(cache_dir, "queries")
        self.ttl = ttl
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def _get_key(self, query, config_hash=""):
        combined = f"{query}:{config_hash}"
        return hashlib.md5(combined.encode()).hexdigest()
    
    def get(self, query, config_hash=""):
        key = self._get_key(query, config_hash)
        cache_file = os.path.join(self.cache_dir, f"{key}.json")
        
        try:
            if os.path.exists(cache_file):
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                
                if time.time() - data.get("timestamp", 0) < self.ttl:
                    return data.get("result")
        except Exception:
            pass
        
        return None
    
    def set(self, query, result, config_hash=""):
        key = self._get_key(query, config_hash)
        cache_file = os.path.join(self.cache_dir, f"{key}.json")
        
        try:
            with open(cache_file, 'w') as f:
                json.dump({
                    "query": query,
                    "result": result,
                    "timestamp": time.time(),
                }, f)
        except Exception:
            pass
    
    def clear(self):
        import shutil
        try:
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)
        except Exception:
            pass
