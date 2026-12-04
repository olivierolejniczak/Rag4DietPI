#!/bin/bash
# RAG System cache - Tiered Query Mode
# Provides three performance tiers: quick, default, deep
set -e
set -a; source ./config.env 2>/dev/null || true; set +a

# Colors
BLUE='\033[1;34m'
GREEN='\033[1;32m'
YELLOW='\033[1;33m'
CYAN='\033[1;36m'
NC='\033[0m'

# Defaults
QUERY_MODE="${QUERY_MODE_DEFAULT:-default}"
QUERY_TEXT=""
QUERY_FLAGS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --mode|-m)
      QUERY_MODE="$2"
      shift 2
      ;;
    --debug|--full|--ultrafast|--rag-only|--web-only|--citations)
      QUERY_FLAGS="$QUERY_FLAGS $1"
      shift
      ;;
    --help|-h)
      echo -e "${BLUE}Usage:${NC} $0 [--mode quick|default|deep] [QUERY_FLAGS] <question>"
      echo ""
      echo -e "${GREEN}Performance Modes:${NC}"
      echo "  quick   - Rapid response (90s timeout, 3000 chars context, 150 tokens)"
      echo "  default - Balanced (180s timeout, 8000 chars context, 800 tokens)"
      echo "  deep    - Comprehensive (600s timeout, 15000 chars context, 2000 tokens)"
      echo ""
      echo -e "${GREEN}Compatible Flags:${NC} --debug --full --citations --rag-only --web-only"
      echo ""
      echo -e "${GREEN}Examples:${NC}"
      echo "  $0 --mode quick 'What is RAG?'"
      echo "  $0 --mode deep 'Analyze the performance implications of...'"
      exit 0
      ;;
    *)
      QUERY_TEXT="$QUERY_TEXT $1"
      shift
      ;;
  esac
done

QUERY_TEXT="${QUERY_TEXT# }"  # Trim leading space

if [ -z "$QUERY_TEXT" ]; then
  echo -e "${BLUE}Usage:${NC} $0 [--mode quick|default|deep] [QUERY_FLAGS] <question>"
  echo ""
  echo -e "${GREEN}Performance Modes:${NC}"
  echo "  quick   - Rapid (90s, 3000 chars, 150 tokens)"
  echo "  default - Balanced (180s, 8000 chars, 800 tokens)"
  echo "  deep    - Comprehensive (600s, 15000 chars, 2000 tokens)"
  echo ""
  echo -e "${GREEN}Flags:${NC} --debug --full --citations --rag-only --web-only"
  exit 1
fi

# Select tier parameters
case "$QUERY_MODE" in
  quick|ultrafast|fast)
    TIMEOUT="${LLM_TIMEOUT_QUICK:-90}"
    MAX_CONTEXT="${MAX_CONTEXT_CHARS_QUICK:-3000}"
    NUM_PREDICT="${NUM_PREDICT_QUICK:-150}"
    MODE_LABEL="quick"
    ;;
  deep|research|comprehensive)
    TIMEOUT="${LLM_TIMEOUT_DEEP:-600}"
    MAX_CONTEXT="${MAX_CONTEXT_CHARS_DEEP:-15000}"
    NUM_PREDICT="${NUM_PREDICT_DEEP:-2000}"
    MODE_LABEL="deep"
    ;;
  default|*)
    TIMEOUT="${LLM_TIMEOUT_DEFAULT:-180}"
    MAX_CONTEXT="${MAX_CONTEXT_CHARS:-8000}"
    NUM_PREDICT="${NUM_PREDICT_DEFAULT:-800}"
    MODE_LABEL="default"
    ;;
esac

echo -e "${CYAN}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${CYAN}║${NC} Mode: ${YELLOW}${MODE_LABEL}${NC} | Timeout: ${TIMEOUT}s | Context: ${MAX_CONTEXT} | Tokens: ${NUM_PREDICT}"
echo -e "${CYAN}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

# Export overrides to environment for Python
export LLM_TIMEOUT_OVERRIDE=$TIMEOUT
export MAX_CONTEXT_CHARS_OVERRIDE=$MAX_CONTEXT
export NUM_PREDICT_OVERRIDE=$NUM_PREDICT
export QUERY_MODE_ACTIVE=$MODE_LABEL

# Execute query with selected tier
exec ./query.sh $QUERY_FLAGS "$QUERY_TEXT"
