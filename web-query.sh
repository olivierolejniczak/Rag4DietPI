#!/bin/bash
# web-query.sh - Web-Only Query Shortcut (web)
#
# Usage: ./web-query.sh "your question"
#        ./web-query.sh --verbose "your question"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[ -f "./config.env" ] && { set -a; source ./config.env; set +a; }

VERBOSE=false
DEBUG=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --verbose|-v) VERBOSE=true; shift ;;
        --debug) DEBUG=true; VERBOSE=true; shift ;;
        --help|-h)
            echo "Usage: ./web-query.sh [options] \"your question\""
            echo ""
            echo "Options:"
            echo "  --verbose, -v  Show verbose output"
            echo "  --debug        Show debug output"
            exit 0
            ;;
        -*) shift ;;
        *) break ;;
    esac
done

QUERY="$*"

if [ -z "$QUERY" ]; then
    echo "Usage: ./web-query.sh \"your question\""
    echo ""
    echo "Web-Only Mode (web): Uses web search instead of RAG."
    exit 1
fi

echo "============================================"
echo " RAG System web - Web-Only Query"
echo "============================================"
echo ""

export SEARXNG_URL="${SEARXNG_URL:-http://localhost:8085/search}"
export SEARXNG_TIMEOUT="${SEARXNG_TIMEOUT:-15}"
export WEB_ONLY_MAX_RESULTS="${WEB_ONLY_MAX_RESULTS:-5}"
export WEB_ONLY_TIMEOUT="${WEB_ONLY_TIMEOUT:-60}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export LLM_MODEL="${LLM_MODEL:-rag-default}"
export TEMPERATURE="${TEMPERATURE:-0.2}"
export NUM_PREDICT_DEFAULT="${NUM_PREDICT_DEFAULT:-800}"

[ "$VERBOSE" = true ] && export VERBOSE=true
[ "$DEBUG" = true ] && export DEBUG=true

python3 ./lib/web_only_query.py "$QUERY"
