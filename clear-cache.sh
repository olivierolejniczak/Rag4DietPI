#!/bin/bash
# Clear Cache Utility cache
set -a; source ./config.env 2>/dev/null || true; set +a

echo "Clearing query caches..."

# Clear query cache (lib/query_cache.py -> ./cache/queries)
QUERY_CACHE_D="${CACHE_DIR:-./cache}/queries"
if [ -d "$QUERY_CACHE_D" ]; then
  rm -f "$QUERY_CACHE_D"/*.json 2>/dev/null
  echo "[OK] Query cache cleared"
fi

# Clear conversation memory
if [ -f "${MEMORY_FILE:-./cache/memory.json}" ]; then
  rm -f "${MEMORY_FILE:-./cache/memory.json}"
  echo "[OK] Conversation memory cleared"
fi

# Recreate directories
mkdir -p "$QUERY_CACHE_D"

echo ""
echo "Cache cleared successfully"
echo "Note: FastEmbed models NOT cleared (intentional)"
