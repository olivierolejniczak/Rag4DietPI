#!/bin/bash
# RAG Document Ingestion web (Final)
# Features: File ingestion + Website crawling

cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

# Headless mode
export OPENCV_LOG_LEVEL=ERROR
export UNSTRUCTURED_USE_GPU=false
export LIBGL_ALWAYS_SOFTWARE=1
export TMPDIR="${TMPDIR:-/tmp}"

# Export config
export QDRANT_HOST QDRANT_GRPC_PORT COLLECTION_NAME DOCUMENTS_DIR
export SPARSE_EMBED_ENABLED SPARSE_EMBED_MODEL HYBRID_SEARCH_MODE
export CHUNK_SIZE CHUNK_OVERLAP FASTEMBED_MODEL FASTEMBED_CACHE_DIR EMBEDDING_DIMENSION
export PARENT_CHUNKING_ENABLED PARENT_MAX_CHARS
export DENSE_VECTOR_NAME SPARSE_VECTOR_NAME
export CSV_NL_TRANSFORM_ENABLED CSV_NL_DUAL_MODE CSV_NL_LANG
export WEB_CRAWLER_MAX_PAGES WEB_CRAWLER_MAX_DEPTH WEB_CRAWLER_DELAY
export DEBUG DOC_DEDUP_ENABLED

FORCE="" DEBUG_FLAG="" RECREATE="" TARGET="" URL_MODE="" URL=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE="--force"; shift ;;
        --debug) DEBUG_FLAG="--debug"; export DEBUG=true; shift ;;
        --recreate) RECREATE="--recreate"; shift ;;
        --url) URL_MODE=true; URL="$2"; shift 2 ;;
        --formats)
            echo "Supported formats:"
            echo "  Documents: .pdf .docx .doc .pptx .xlsx .xls .rtf .odt"
            echo "  Text: .txt .md .html .csv .tsv .json .xml"
            echo "  Images: .png .jpg .jpeg .gif .bmp .tiff (OCR)"
            echo "  Email: .eml .msg"
            echo "  Code: .py .ps1 .sh .sql .js .ts .java .cs .go .rs"
            exit 0 ;;
        --help|-h)
            echo "Usage: ./ingest.sh [options] [path]"
            echo ""
            echo "Options:"
            echo "  --url URL      Crawl website and ingest"
            echo "  --force        Re-process all files"
            echo "  --recreate     Delete and recreate collection"
            echo "  --debug        Debug output"
            echo "  --formats      Show supported formats"
            echo ""
            echo "Examples:"
            echo "  ./ingest.sh                              # ./documents"
            echo "  ./ingest.sh /path/to/file.pdf            # Single file"
            echo "  ./ingest.sh --url https://example.com    # Website"
            exit 0 ;;
        *) [ -z "$TARGET" ] && TARGET="$1"; shift ;;
    esac
done

# web: URL ingestion mode
if [ "$URL_MODE" = true ]; then
    [[ ! "$URL" =~ ^https?:// ]] && URL="https://$URL"
    echo "============================================"
    echo " RAG Website Ingestion web"
    echo "============================================"
    echo "URL: $URL"
    echo "Max pages: ${WEB_CRAWLER_MAX_PAGES:-50}"
    echo ""
    python3 ./lib/web_crawler.py "$URL" $DEBUG_FLAG
    exit $?
fi

# Standard file ingestion
[ -z "$TARGET" ] && TARGET="${DOCUMENTS_DIR:-./documents}"

echo "============================================"
echo " RAG Document Ingestion web"
echo "============================================"
echo "Target: $TARGET"
echo "Collection: ${COLLECTION_NAME:-documents}"
echo "Hybrid: ${HYBRID_SEARCH_MODE:-native}"
echo "CSV Dual Mode: ${CSV_NL_DUAL_MODE:-true}"
echo ""

[ ! -e "$TARGET" ] && { echo "[ERROR] Path not found: $TARGET"; exit 1; }

python3 ./lib/ingest_main.py "$TARGET" $FORCE $DEBUG_FLAG $RECREATE
