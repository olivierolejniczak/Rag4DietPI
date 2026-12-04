#!/bin/bash
# extract.sh - Structured Extraction from Documents (System)
#
# Usage: ./extract.sh document.pdf "list all people"
#        ./extract.sh contract.pdf "extract dates and amounts"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

[ -f "./config.env" ] && { set -a; source ./config.env; set +a; }

if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: ./extract.sh <document> <what to extract>"
    echo ""
    echo "Examples:"
    echo "  ./extract.sh contract.pdf 'list all people and their roles'"
    echo "  ./extract.sh invoice.pdf 'extract amounts'"
    echo "  ./extract.sh report.docx 'find all company names'"
    echo ""
    echo "Extraction Mode (System): Extracts structured information"
    echo "from entire document, deduplicates results."
    exit 1
fi

FILE_PATH="$1"
shift
QUERY="$*"

if [ ! -f "$FILE_PATH" ]; then
    echo "Error: File not found: $FILE_PATH"
    exit 1
fi

echo "============================================"
echo " RAG System - Document Extraction"
echo "============================================"
echo ""
echo "File: $FILE_PATH"
echo "Extract: $QUERY"
echo ""

export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export LLM_MODEL="${LLM_MODEL:-rag-default}"
export EXTRACTION_CHUNK_SIZE="${EXTRACTION_CHUNK_SIZE:-3000}"
export EXTRACTION_DEDUP_THRESHOLD="${EXTRACTION_DEDUP_THRESHOLD:-0.85}"

python3 ./lib/extraction.py "$FILE_PATH" "$QUERY"
