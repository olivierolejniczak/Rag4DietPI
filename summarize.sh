#!/bin/bash
# summarize.sh - Map/Reduce Document Summarization (System)
#
# Usage: ./summarize.sh document.pdf
#        ./summarize.sh document.pdf "focus on financial data"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[ -f "./config.env" ] && { set -a; source ./config.env; set +a; }

usage() {
    # Print the command exactly as invoked ($0), so examples are runnable
    # whether called via ./summarize.sh, an absolute path, or on $PATH.
    echo "Usage: $0 <document> [more documents...] [focus request...]"
    echo ""
    echo "Examples:"
    echo "  $0 contract.pdf"
    echo "  $0 report.docx focus on recommendations"
    echo "  $0 ./docs/*.pdf            # summarize every match"
    echo ""
    echo "Map/Reduce Mode (System): summarizes entire documents via chunked"
    echo "processing. Multiple files are summarized in turn; all non-file"
    echo "arguments are joined into the focus request (quotes optional)."
}

if [ -z "$1" ]; then
    usage
    exit 1
fi

# Separate existing files from the focus request. A glob like *.pdf expands to
# many paths; summarize each instead of dropping the rest or mistaking the 2nd
# file path for the prompt. -h/--help prints usage. Every non-file argument is
# joined into the focus request, so it works with or without quotes.
FILES=()
QUERY_PARTS=()
for arg in "$@"; do
    case "$arg" in
        -h|--help) usage; exit 0 ;;
    esac
    if [ -f "$arg" ]; then
        FILES+=("$arg")
    else
        QUERY_PARTS+=("$arg")
    fi
done

if [ "${#FILES[@]}" -eq 0 ]; then
    echo "Error: no existing document given." >&2
    if [ "${#QUERY_PARTS[@]}" -gt 0 ]; then
        echo "These arguments are not existing files:" >&2
        printf '  - %s\n' "${QUERY_PARTS[@]}" >&2
    fi
    echo "" >&2
    usage >&2
    exit 1
fi

QUERY="${QUERY_PARTS[*]}"
QUERY="${QUERY:-Summarize this document}"

export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export LLM_MODEL="${LLM_MODEL:-rag-default}"
export MAPREDUCE_CHUNK_SIZE="${MAPREDUCE_CHUNK_SIZE:-4000}"
export MAPREDUCE_BATCH_SIZE="${MAPREDUCE_BATCH_SIZE:-3}"
export MAPREDUCE_CHUNK_TIMEOUT="${MAPREDUCE_CHUNK_TIMEOUT:-120}"

echo "============================================"
echo " RAG System - Document Summarization"
echo "============================================"
echo ""
[ "${#FILES[@]}" -gt 1 ] && echo "Documents: ${#FILES[@]} | Request: $QUERY" && echo ""

rc=0
for FILE_PATH in "${FILES[@]}"; do
    [ "${#FILES[@]}" -gt 1 ] && echo "────────────────────────────────────────────"
    echo "File: $FILE_PATH"
    echo "Request: $QUERY"
    echo ""
    python3 ./lib/map_reduce.py "$FILE_PATH" "$QUERY" || rc=1
    echo ""
done
exit $rc
