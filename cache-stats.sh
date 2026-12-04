#!/bin/bash
# Cache Statistics Viewer cache
set -a; source ./config.env 2>/dev/null || true; set +a

# Colors
GREEN='\033[1;32m'
CYAN='\033[1;36m'
YELLOW='\033[1;33m'
BLUE='\033[1;34m'
NC='\033[0m'

echo -e "${CYAN}════════════════════════════════════════${NC}"
echo -e "${CYAN}  Cache Statistics - $(date '+%H:%M:%S')${NC}"
echo -e "${CYAN}════════════════════════════════════════${NC}"
echo ""

# ========== Query Cache (the layer actually used by the pipeline) ==========
QUERY_CACHE_D="${CACHE_DIR:-./cache}/queries"
if [ -d "$QUERY_CACHE_D" ]; then
  echo -e "${GREEN}Query Cache:${NC}"
  QUERY_FILES=$(find "$QUERY_CACHE_D" -name "*.json" -type f 2>/dev/null | wc -l)
  QUERY_SIZE=$(du -sh "$QUERY_CACHE_D" 2>/dev/null | cut -f1 || echo "0")
  echo "  Files: $QUERY_FILES"
  echo "  Size: $QUERY_SIZE"
  echo "  TTL: ${QUERY_CACHE_TTL:-3600}s"
  echo ""
fi

# ========== FastEmbed Model Cache ==========
if [ -d "./cache/fastembed" ]; then
  echo -e "${GREEN}FastEmbed Model Cache:${NC}"
  
  FASTEMBED_SIZE=$(du -sh "./cache/fastembed" 2>/dev/null | cut -f1 || echo "0")
  FASTEMBED_MODELS=$(find "./cache/fastembed" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
  
  echo "  Models: $FASTEMBED_MODELS"
  echo "  Size: $FASTEMBED_SIZE"
  echo "  Note: Persistent (not cleared by clear-cache.sh)"
  echo ""
fi

# ========== Conversation Memory ==========
if [ -f "${MEMORY_FILE:-./cache/memory.json}" ]; then
  echo -e "${GREEN}Conversation Memory:${NC}"
  
  MEMORY_SIZE=$(stat -c%s "${MEMORY_FILE:-./cache/memory.json}" 2>/dev/null || echo "0")
  MEMORY_SIZE_HR=$(numfmt --to=iec-i --suffix=B $MEMORY_SIZE 2>/dev/null || echo "${MEMORY_SIZE}B")
  
  echo "  Size: $MEMORY_SIZE_HR"
  echo ""
fi

# ========== Total ==========
TOTAL_SIZE=$(du -sh "${CACHE_DIR:-./cache}" 2>/dev/null | cut -f1 || echo "0")
echo -e "${CYAN}Total Cache Size:${NC} $TOTAL_SIZE"
echo ""

echo -e "${YELLOW}Commands:${NC}"
echo "  Clear query cache: ./clear-cache.sh"
echo "  Clear all (incl. models): rm -rf ./cache && mkdir -p ./cache"
