#!/bin/bash
cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

QDRANT_HOST="${QDRANT_HOST:-http://localhost:6333}"
COLLECTION="${COLLECTION_NAME:-documents}"

echo "Clearing collection: $COLLECTION"
read -p "Are you sure? (y/N) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    curl -s --max-time 10 -X DELETE "${QDRANT_HOST}/collections/${COLLECTION}"
    rm -rf .ingest_tracking/*
    echo "[OK] Collection cleared"
else
    echo "Cancelled"
fi
