#!/bin/bash
# Experimental agentic-loop variant of query.sh (see plan: vast-toasting-stearns).
# Flag parsing/env-export/dispatch is a verbatim clone of query.sh so that
# --rag-only/--web-only/--ultrafast/default all behave identically. Only
# --full (deep tier) diverges: when AGENTIC_DEEP_ENABLED=true, it first tries
# lib/agentic_deep.py's ReAct-style loop and falls back to the same fixed
# query_main.py pipeline query.sh uses when the loop fails or is disabled.
# Modes: default, --rag-only, --web-only, --ultrafast, --full

cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

export OLLAMA_HOST LLM_MODEL TEMPERATURE QDRANT_HOST QDRANT_GRPC_PORT COLLECTION_NAME
export ANSWER_LANG
export SPARSE_EMBED_ENABLED HYBRID_SEARCH_MODE FASTEMBED_MODEL
export SEARXNG_URL WEB_SEARCH_ENABLED
export CRAG_ENABLED CRAG_THRESHOLD
export RERANK_ENABLED RELEVANCE_THRESHOLD
export SPELLCHECK_ENABLED QUERY_NORMALIZE_ENABLED SPELLCHECK_WHITELIST_FILE DEBUG VERBOSE
export ADAPTIVE_ENABLED MAX_TIER ESCALATE_CONFIDENCE_MIN
export SOURCE
export AGENTIC_DEEP_ENABLED="${AGENTIC_DEEP_ENABLED:-false}"
export AGENTIC_MAX_STEPS="${AGENTIC_MAX_STEPS:-4}"
export AGENTIC_GATE_CATEGORIES="${AGENTIC_GATE_CATEGORIES:-factual}"

# Default settings
MODE="default"
DEBUG_FLAG=""
EXTRA_ARGS=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --rag-only)
            MODE="rag-only"
            export HYDE_ENABLED=false CRAG_ENABLED=false RERANK_ENABLED=false
            export MEMORY_ENABLED=false QUERY_CACHE_ENABLED=true
            export ADAPTIVE_ENABLED=false
            shift ;;
        --web-only)
            MODE="web-only"
            export ADAPTIVE_ENABLED=false
            shift ;;
        --ultrafast)
            MODE="ultrafast"
            export HYDE_ENABLED=false CRAG_ENABLED=false RERANK_ENABLED=false
            export MULTIPASS_ENABLED=false STEPBACK_ENABLED=false
            export ADAPTIVE_ENABLED=false
            export NUM_PREDICT=${NUM_PREDICT_ULTRAFAST:-400}
            export LLM_TIMEOUT_OVERRIDE=${LLM_TIMEOUT_ULTRAFAST:-90}
            shift ;;
        --full)
            MODE="full"
            export HYDE_ENABLED=true CRAG_ENABLED=true RERANK_ENABLED=true
            export MULTIPASS_ENABLED=true CITATIONS_ENABLED=true
            export HYPOTHETICAL_TITLE_ENABLED=true QUERY_REWRITE_ENABLED=true
            export ADAPTIVE_ENABLED=false
            export NUM_PREDICT=${NUM_PREDICT_FULL:-1200}
            export LLM_TIMEOUT_OVERRIDE=${LLM_TIMEOUT_FULL:-0}
            shift ;;
        --debug) DEBUG_FLAG="--debug"; export DEBUG=true VERBOSE=true; shift ;;
        --multipass) export MULTIPASS_ENABLED=true; shift ;;
        --citations) export CITATIONS_ENABLED=true; shift ;;
        --no-adaptive) export ADAPTIVE_ENABLED=false; shift ;;
        --max-tier)
            shift
            if ! [[ "${1:-}" =~ ^[0-3]$ ]]; then
                echo "Error: --max-tier requires a value 0-3 (got '${1:-}')" >&2
                exit 2
            fi
            export MAX_TIER="$1"
            shift ;;
        --source)
            shift
            if [ -z "${1:-}" ]; then
                echo "Error: --source requires a folder name (e.g. --source MAISONS)" >&2
                exit 2
            fi
            export SOURCE="$1"
            shift ;;
        --list-sources)
            python3 -c "
import sys; sys.path.insert(0, './lib')
from collection_utils import list_source_names
from qdrant_client_helper import get_client
import os
client, _mode = get_client()
base = os.environ.get('COLLECTION_NAME', 'documents')
sources = list_source_names(client, base) if client else []
if sources:
    print('Available --source values:')
    for s in sources:
        print(f'  {s}')
else:
    print('No per-folder collections found yet. Ingest documents first with: ./ingest.sh')
"
            exit 0 ;;
        --list-folders)
            LIST_FOLDERS=1; shift
            if [[ "${1:-}" =~ ^[0-9]+$ ]]; then FOLDERS_DEPTH="$1"; shift; fi ;;
        --no-memory) export MEMORY_ENABLED=false; shift ;;
        --no-cache) export QUERY_CACHE_ENABLED=false; shift ;;
        --clear-cache)
            python3 -c "import sys; sys.path.insert(0,'./lib'); from query_cache import QueryCache; QueryCache().clear(); print('Cache cleared.')"
            exit 0 ;;
        --whitelist-add)
            shift
            python3 -c "import sys; sys.path.insert(0,'./lib'); from spellcheck import add_to_whitelist; r=add_to_whitelist('$1'); print(f'Added: $1' if r else f'Already exists: $1')"
            exit 0 ;;
        --whitelist-show)
            echo "=== Spellcheck Whitelist ==="
            echo "Default terms: $(python3 -c "import sys; sys.path.insert(0,'./lib'); from spellcheck import DEFAULT_WHITELIST; print(len(DEFAULT_WHITELIST))")"
            if [ -f "./cache/spellcheck_whitelist.txt" ]; then
                echo "Custom terms:"
                cat ./cache/spellcheck_whitelist.txt | grep -v '^#' | sort
            else
                echo "No custom whitelist file yet."
            fi
            exit 0 ;;
        --whitelist-auto)
            echo "Auto-populating whitelist from indexed documents..."
            python3 -c "import sys; sys.path.insert(0,'./lib'); from spellcheck import populate_whitelist_from_collection; n=populate_whitelist_from_collection(); print(f'Added {n} new terms')"
            exit 0 ;;
        --agentic) export AGENTIC_DEEP_ENABLED=true; shift ;;
        --no-agentic) export AGENTIC_DEEP_ENABLED=false; shift ;;
        --max-steps)
            shift
            if ! [[ "${1:-}" =~ ^[0-9]+$ ]]; then
                echo "Error: --max-steps requires a positive integer (got '${1:-}')" >&2
                exit 2
            fi
            export AGENTIC_MAX_STEPS="$1"
            shift ;;
        --gate-categories)
            shift
            if [ -z "${1:-}" ]; then
                echo "Error: --gate-categories requires a value (e.g. 'factual' or 'all')" >&2
                exit 2
            fi
            export AGENTIC_GATE_CATEGORIES="$1"
            shift ;;
        --help|-h)
            echo "Usage: ./agentic-query.sh [options] 'question'"
            echo ""
            echo "Experimental clone of query.sh. Modes: (default), --rag-only,"
            echo "--web-only, --ultrafast, --full."
            echo ""
            echo "Agentic-loop options (deep/--full tier only):"
            echo "  --agentic      Force-enable the ReAct-style agentic loop"
            echo "  --no-agentic   Force-disable it (use the fixed pipeline)"
            echo "  --max-steps N  Max tool-call steps before the loop must answer (default 4)"
            echo "  --gate-categories LIST"
            echo "                 Comma-separated categories routed to the loop (default 'factual');"
            echo "                 other categories fall back to the fixed pipeline. 'all' disables the gate."
            echo ""
            echo "All other options match query.sh --help."
            exit 0 ;;
        --*)
            echo "Error: unknown option '$1'" >&2
            echo "Try: ./agentic-query.sh --help" >&2
            exit 2 ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift ;;
    esac
done

QUERY=$(echo "$EXTRA_ARGS" | sed 's/^ *//')

# --list-folders: deferred so --source is captured wherever it appears.
if [ -n "${LIST_FOLDERS:-}" ]; then
    python3 -c "
import sys, os; sys.path.insert(0, './lib')
from collection_utils import collection_for_source, list_ingest_collections, list_folders
from qdrant_client_helper import get_client
base = os.environ.get('COLLECTION_NAME', 'documents')
docs = os.environ.get('DOCUMENTS_DIR', '/root/documents')
depth = ${FOLDERS_DEPTH:-0} or None
src = os.environ.get('SOURCE', '')
if src:
    cols = [collection_for_source(src, base)]
else:
    client, _m = get_client()
    cols = list_ingest_collections(client, base) if client else [base]
found = False
for col in cols:
    rows = [(d, n) for d, n in list_folders(col, docs, depth=depth) if d]
    if not rows:
        continue
    found = True
    print(f'# {col}')
    for d, n in rows:
        print(f'  {n:4d}  {d}')
if not found:
    print('No folders found. Check --source or ingest documents first with: ./ingest.sh')
"
    exit 0
fi

case $MODE in
    ultrafast) export QUERY_MODE_ACTIVE=quick ;;
    full)      export QUERY_MODE_ACTIVE=deep ;;
    *)         export QUERY_MODE_ACTIVE=default
               export ADAPTIVE_ENABLED=${ADAPTIVE_ENABLED:-true} ;;
esac

if [ -z "$QUERY" ]; then
    echo "Usage: ./agentic-query.sh [options] 'question'"
    echo "Try: ./agentic-query.sh --help"
    exit 1
fi

echo "============================================"
echo " RAG Query (agentic experiment) [$MODE]"
echo "============================================"

case $MODE in
    web-only)
        echo "Mode: Web-Only (bypass RAG)"
        echo ""
        python3 ./lib/web_only_query.py "$QUERY"
        ;;
    rag-only)
        echo "Mode: RAG-Only (no LLM)"
        echo ""
        RAG_ONLY=true python3 ./lib/query_main.py "$QUERY"
        ;;
    full)
        if [ "$AGENTIC_DEEP_ENABLED" = "true" ]; then
            echo "Mode: $MODE (agentic loop, max $AGENTIC_MAX_STEPS steps; falls back to fixed pipeline on failure)"
            echo ""
            python3 ./lib/agentic_deep.py "$QUERY"
        else
            echo "Mode: $MODE (fixed pipeline; AGENTIC_DEEP_ENABLED=false)"
            echo ""
            python3 ./lib/query_entry.py "$QUERY"
        fi
        ;;
    *)
        echo "Mode: $MODE"
        echo ""
        python3 ./lib/query_entry.py "$QUERY"
        ;;
esac
