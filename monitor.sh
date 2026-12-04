#!/bin/bash
# RAG System Monitor cache
# Real-time system monitoring with live refresh
set -e

# Colors
RED='\033[1;31m'
GREEN='\033[1;32m'
YELLOW='\033[1;33m'
CYAN='\033[1;36m'
BLUE='\033[1;34m'
NC='\033[0m'

# Configuration
set -a; source ./config.env 2>/dev/null || true; set +a
REFRESH_INTERVAL=${1:-5}

while true; do
  clear
  echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
  echo -e "${CYAN}  RAG System Monitor cache - $(date '+%d/%m/%Y %H:%M:%S')${NC}"
  echo -e "${CYAN}═══════════════════════════════════════════════════════════${NC}"
  echo ""
  
  # ========== Services Status ==========
  echo -e "${BLUE}▌ Services Status${NC}"
  
  # Docker
  if systemctl is-active --quiet docker 2>/dev/null; then
    echo -e "  ${GREEN}✓${NC} Docker: Running"
  else
    echo -e "  ${RED}✗${NC} Docker: Stopped"
  fi
  
  # Qdrant
  QDRANT_STATUS=$(curl -s --max-time 2 "${QDRANT_HOST:-http://localhost:6333}/collections" 2>/dev/null)
  if [ -n "$QDRANT_STATUS" ]; then
    QDRANT_COLLECTIONS=$(echo "$QDRANT_STATUS" | grep -o '"collections":\[' | wc -l 2>/dev/null || echo "?")
    echo -e "  ${GREEN}✓${NC} Qdrant: Running"
  else
    echo -e "  ${RED}✗${NC} Qdrant: Not responding"
  fi
  
  # Backend LLM (llama-swap)
  _LLM_BASE="${LLM_API_BASE:-http://127.0.0.1:11434/v1}"
  LLM_STATUS=$(curl -sf --max-time 2 "${_LLM_BASE}/models" 2>/dev/null)
  if [ -n "$LLM_STATUS" ]; then
    LOADED=$(curl -sf --max-time 2 "${_LLM_BASE%/v1}/running" 2>/dev/null | python3 -c 'import sys,json;d=json.load(sys.stdin);print(",".join(m.get("model","") for m in d.get("running",[])) or "idle")' 2>/dev/null || echo "?")
    echo -e "  ${GREEN}✓${NC} LLM backend (llama-swap): Running [modele: ${LOADED:-idle}]"
  else
    echo -e "  ${RED}✗${NC} LLM backend (llama-swap): Not responding"
  fi
  
  # SearXNG
  SEARXNG_STATUS=$(curl -s --max-time 2 "${SEARXNG_URL:-http://localhost:8085/search}?q=test&format=json" 2>/dev/null)
  if echo "$SEARXNG_STATUS" | grep -q '"results"' 2>/dev/null; then
    echo -e "  ${GREEN}✓${NC} SearXNG: Running"
  else
    echo -e "  ${YELLOW}⚠${NC} SearXNG: Limited"
  fi
  
  echo ""
  
  # ========== Resources ==========
  echo -e "${BLUE}▌ Docker Containers${NC}"
  docker stats --no-stream --format "  {{.Name}}: CPU {{.CPUPerc}} | Mem {{.MemUsage}}" 2>/dev/null | \
    grep -E "qdrant|searxng" || echo "  No monitored containers"
  echo ""
  
  # ========== Qdrant Collection ==========
  echo -e "${BLUE}▌ Qdrant Collection${NC}"
  COLL_INFO=$(curl -s --max-time 2 "${QDRANT_HOST:-http://localhost:6333}/collections/${COLLECTION_NAME:-documents}" 2>/dev/null)
  if [ -n "$COLL_INFO" ]; then
    POINTS=$(echo "$COLL_INFO" | grep -o '"points_count":[0-9]*' | cut -d: -f2 || echo "?")
    echo "  Collection: ${COLLECTION_NAME:-documents}"
    echo "  Points: $POINTS"
  else
    echo "  Cannot connect to Qdrant"
  fi
  echo ""
  
  # ========== Cache Status ==========
  echo -e "${BLUE}▌ Cache Status${NC}"
  # Query cache used by the pipeline (lib/query_cache.py -> $CACHE_DIR/queries).
  QUERY_CACHE_D="${CACHE_DIR:-./cache}/queries"
  if [ -d "$QUERY_CACHE_D" ]; then
    QUERY_CACHE=$(find "$QUERY_CACHE_D" -name "*.json" -type f 2>/dev/null | wc -l)
    echo "  Query cache: $QUERY_CACHE entries"
  else
    echo "  Query cache: 0 entries"
  fi
  
  # Memory
  if [ -f "${MEMORY_FILE:-./cache/memory.json}" ]; then
    MEMORY_SIZE=$(stat -c%s "${MEMORY_FILE:-./cache/memory.json}" 2>/dev/null || echo "0")
    echo "  Conversation memory: ${MEMORY_SIZE}B"
  fi
  
  # Total cache size
  CACHE_SIZE=$(du -sh "${CACHE_DIR:-./cache}" 2>/dev/null | cut -f1 || echo "0")
  echo -e "  ${CYAN}Total:${NC} $CACHE_SIZE"
  echo ""
  
  # ========== System Load ==========
  echo -e "${BLUE}▌ System Load${NC}"
  LOAD=$(uptime | awk -F'load average:' '{print $2}')
  echo "  Load:$LOAD"
  
  FREE_MEM=$(free -h | awk '/^Mem:/ {print $4}')
  SWAP_USED=$(free -h | awk '/^Swap:/ {print $3}')
  echo "  Free RAM: $FREE_MEM | Swap: $SWAP_USED"
  echo ""
  
  echo -e "${CYAN}Refresh: ${REFRESH_INTERVAL}s | Press Ctrl+C to exit${NC}"
  sleep $REFRESH_INTERVAL
done
