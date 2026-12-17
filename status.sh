#!/bin/bash
set -a; source ./config.env 2>/dev/null || true; set +a

G='\033[1;32m'; R='\033[1;31m'; Y='\033[1;33m'; B='\033[1;34m'; C='\033[1;36m'; M='\033[1;35m'; N='\033[0m'

echo "=== RAG System Status ==="
echo ""

# profiling: System Profile
echo "=== System Profile ==="
echo -e "RAM: ${C}${SYSTEM_RAM_GB:-?}GB${N} | CPUs: ${C}${SYSTEM_CPU_COUNT:-?}${N} @ ${C}${SYSTEM_CPU_MHZ:-?}MHz${N}"
echo -e "CPU Score: ${C}${SYSTEM_CPU_SCORE:-?}${N} | Arch: ${C}${SYSTEM_ARCH:-?}${N}"
echo -e "Batch Size: ${C}${QDRANT_BATCH_SIZE:-64}${N} | Embedding: ${C}${FASTEMBED_MODEL:-bge-small}${N}"
echo ""

# Services
echo "=== Services ==="
echo -n "Docker: "
systemctl is-active --quiet docker && echo -e "${G}OK${N}" || echo -e "${R}NOT running${N}"

echo -n "Qdrant: "
QDRANT_HEALTH=$(curl -s --max-time 2 "${QDRANT_HOST:-http://localhost:6333}/collections" 2>/dev/null)
if [ -n "$QDRANT_HEALTH" ]; then
    POINTS=$(curl -s --max-time 2 "${QDRANT_HOST:-http://localhost:6333}/collections/${COLLECTION_NAME:-documents}" 2>/dev/null | grep -o '"points_count":[0-9]*' | cut -d: -f2)
    [ -n "$POINTS" ] && echo -e "${G}OK${N} ($POINTS points)" || echo -e "${G}OK${N} (no collection yet)"
else
    echo -e "${R}NOT running${N}"
fi

echo -n "LLM backend (llama-swap): "
curl -sf --max-time 2 "${LLM_API_BASE:-http://127.0.0.1:11434/v1}/models" > /dev/null 2>&1 && echo -e "${G}OK${N}" || echo -e "${R}NOT running${N}"

echo -n "SearXNG: "
curl -s --max-time 2 "${SEARXNG_URL:-http://localhost:8085/search}?q=test&format=json" 2>/dev/null | grep -q '"results"' && echo -e "${G}OK${N}" || echo -e "${Y}Limited${N}"

echo -n "Ingest API (LAN, opt-in): "
if systemctl list-unit-files 2>/dev/null | grep -q '^rag-ingest-api\.service'; then
    curl -sf --max-time 2 "http://127.0.0.1:${INGEST_API_PORT:-8090}/" > /dev/null 2>&1 && echo -e "${G}OK${N} (:${INGEST_API_PORT:-8090})" || echo -e "${R}NOT running${N}"
else
    echo -e "${Y}not installed${N} (setup-rag-ingest-api.sh)"
fi

echo -n "Query UI (LAN, opt-in): "
if systemctl list-unit-files 2>/dev/null | grep -q '^rag-query-ui\.service'; then
    curl -sf --max-time 2 "http://127.0.0.1:${QUERY_UI_PORT:-8091}/" > /dev/null 2>&1 && echo -e "${G}OK${N} (:${QUERY_UI_PORT:-8091})" || echo -e "${R}NOT running${N}"
else
    echo -e "${Y}not installed${N} (setup-rag-query-ui.sh)"
fi

echo ""
echo "=== Python Components ==="
python3 -c "from fastembed import TextEmbedding" 2>/dev/null && echo -e "FastEmbed: ${G}OK${N}" || echo -e "FastEmbed: ${R}Missing${N}"
python3 -c "from qdrant_client import QdrantClient" 2>/dev/null && echo -e "Qdrant Client: ${G}OK${N}" || echo -e "Qdrant Client: ${R}Missing${N}"
python3 -c "from unstructured.partition.auto import partition" 2>/dev/null && echo -e "Unstructured: ${G}OK${N}" || echo -e "Unstructured: ${R}Missing${N}"
python3 -c "from spellchecker import SpellChecker" 2>/dev/null && echo -e "Spellcheck: ${G}OK${N} (pyspellchecker)" || echo -e "Spellcheck: ${Y}Unavailable${N}"
python3 -c "from flashrank import Ranker" 2>/dev/null && echo -e "FlashRank: ${G}OK${N}" || echo -e "FlashRank: ${R}Missing (required for query gate)${N}"

echo ""
echo "=== System Features ==="
echo -e "Map/Reduce: ${M}${MAPREDUCE_ENABLED:-true}${N} | Extraction: ${M}${EXTRACTION_ENABLED:-true}${N} | Reflection: ${M}${REFLECTION_ENABLED:-true}${N}"

echo ""
echo "=== profiling Features ==="
echo -n "Tesseract FR: "
tesseract --list-langs 2>/dev/null | grep -q "fra" && echo -e "${G}OK${N}" || echo -e "${Y}Missing${N}"
echo -n "Antiword: "
command -v antiword &>/dev/null && echo -e "${G}OK${N}" || echo -e "${Y}Missing${N}"
echo -n "LibreOffice (soffice, .doc/.ppt conversion): "
command -v soffice &>/dev/null && echo -e "${G}OK${N}" || echo -e "${Y}Missing${N}"
echo -n "Pandoc (.odt/.ods/.odp conversion): "
command -v pandoc &>/dev/null && echo -e "${G}OK${N}" || echo -e "${Y}Missing${N}"

echo ""
echo "=== Commands ==="
echo "Summarize:  ./query.sh --summarize document.pdf"
echo "Extract:    ./query.sh --extract 'list all names' document.pdf"
echo "Tiered:     ./query-tiered-cache.sh --mode quick|default|deep 'question'"
echo "Monitor:    ./monitor.sh"
echo "Web-Only:   ./query.sh --web-only 'question'"
echo ""
