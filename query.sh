#!/bin/bash
# RAG Query cache (Final)
# Modes: default, --rag-only, --web-only, --ultrafast, --full

cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

export OLLAMA_HOST LLM_MODEL TEMPERATURE QDRANT_HOST QDRANT_GRPC_PORT COLLECTION_NAME
export ANSWER_LANG
export SPARSE_EMBED_ENABLED HYBRID_SEARCH_MODE FASTEMBED_MODEL
export SEARXNG_URL WEB_SEARCH_ENABLED
export CRAG_ENABLED CRAG_THRESHOLD
export RERANK_ENABLED RELEVANCE_THRESHOLD
export SPELLCHECK_ENABLED QUERY_NORMALIZE_ENABLED SPELLCHECK_WHITELIST_FILE
export DEBUG VERBOSE
export ADAPTIVE_ENABLED MAX_TIER ESCALATE_CONFIDENCE_MIN
export SOURCE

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
        --help|-h)
            echo "Usage: ./query.sh [options] 'question'"
            echo ""
            echo "Modes:"
            echo "  (default)     Adaptive cascade: cache -> rag -> multipass -> web -> full"
            echo "  --rag-only    Retrieval only, no LLM (<1s)"
            echo "  --web-only    Web search bypass RAG (~30s)"
            echo "  --ultrafast   Minimal features, single pass (~30-45s)"
            echo "  --full        All features + CRAG, single pass (~3-5min)"
            echo ""
            echo "Options:"
            echo "  --debug       Show debug output"
            echo "  --multipass   Enable multi-pass retrieval"
            echo "  --citations   Enable source citations (adds a Sources list)"
            echo "  --no-adaptive Disable the cascade (single pass in default mode)"
            echo "  --max-tier N  Cap escalation: 0=rag 1=+multipass 2=+web 3=full"
            echo "  --no-memory   Disable conversation memory"
            echo "  --no-cache    Disable query cache"
            echo "  --clear-cache Clear the query cache"
            echo "  --source NAME Restrict to one top-level documents folder"
            echo "                (default: fan out across all folders, keep best)"
            echo "  --list-sources List available --source folder names and exit"
            echo "  --list-folders [DEPTH]  List sub-folders in a source (with file"
            echo "                counts) and exit; pair with --source. DEPTH limits"
            echo "                path segments (e.g. 3 -> .../property/contrat)."
            echo ""
            echo "Whitelist (cache):"
            echo "  --whitelist-add TERM  Add term to spellcheck whitelist"
            echo "  --whitelist-show      Show current whitelist"
            echo "  --whitelist-auto      Auto-populate from indexed docs"
            exit 0 ;;
        --*)
            echo "Error: unknown option '$1'" >&2
            echo "Try: ./query.sh --help" >&2
            exit 2 ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift ;;
    esac
done

QUERY=$(echo "$EXTRA_ARGS" | sed 's/^ *//')

# --list-folders: deferred so --source is captured wherever it appears. Scrolls
# the source collection's payloads and prints its folder tree (one "Contrat
# <Name>" folder per tenant, etc.) -- deterministic, no LLM/vector search.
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

# Mapping mode -> tier LLM (pilote la selection du modele dans llm_helper.py).
# The default mode runs the adaptive cascade (rag -> multipass -> web -> full),
# unless the caller pinned a mode or passed --no-adaptive.
case $MODE in
    ultrafast) export QUERY_MODE_ACTIVE=quick ;;
    full)      export QUERY_MODE_ACTIVE=deep ;;
    *)         export QUERY_MODE_ACTIVE=default
               export ADAPTIVE_ENABLED=${ADAPTIVE_ENABLED:-true} ;;
esac

if [ -z "$QUERY" ]; then
    echo "Usage: ./query.sh [options] 'question'"
    echo "Try: ./query.sh --help"
    exit 1
fi

echo "============================================"
echo " RAG Query cache [$MODE]"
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
    *)
        echo "Mode: $MODE"
        echo ""
        python3 ./lib/query_entry.py "$QUERY"
        ;;
esac
