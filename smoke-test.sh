#!/bin/bash
# smoke-test.sh - one end-to-end live query check.
#
# Runs a known question through ./query.sh and checks that the answer
# matches an expected pattern. Exits 0 on PASS, 1 on FAIL.
#
# Usage:
#   ./smoke-test.sh                  # full default pipeline
#   ./smoke-test.sh --rag-only       # retrieval only, no LLM (faster)
#   SMOKE_QUERY='...' SMOKE_EXPECT='regex' ./smoke-test.sh
#
# Environment:
#   SMOKE_QUERY    question to ask (default: the MAISONS rent question)
#   SMOKE_EXPECT   extended regex the output must match (default: the rent)
#   SMOKE_TIMEOUT  max seconds for query.sh (default: 300)

set -u
cd "$(dirname "$0")"

QUERY="${SMOKE_QUERY:-Quel est le montant du loyer payé par Kevin BOUTAMINE en juillet 2025 et pour quel logement ?}"
EXPECT="${SMOKE_EXPECT:-430[.,]00}"
TIMEOUT="${SMOKE_TIMEOUT:-300}"
MODE_ARGS=(--no-cache)

while [ $# -gt 0 ]; do
    case "$1" in
        --rag-only) MODE_ARGS+=(--rag-only); shift ;;
        --timeout)
            if [ -z "${2:-}" ]; then
                echo "Error: --timeout needs a number of seconds" >&2
                exit 2
            fi
            TIMEOUT="$2"; shift 2 ;;
        --help|-h)
            sed -n '2,17p' "$0"
            exit 0 ;;
        *)
            echo "Unknown option: $1 (try --help)" >&2
            exit 2 ;;
    esac
done

if [ ! -x ./query.sh ]; then
    echo "FAIL: ./query.sh not found or not executable"
    exit 1
fi

echo "Query: $QUERY"
START=$(date +%s)
OUT="$(timeout "$TIMEOUT" ./query.sh "${MODE_ARGS[@]}" "$QUERY" 2>&1)"
RC=$?
ELAPSED=$(( $(date +%s) - START ))
echo "$OUT"

if [ "$RC" -ne 0 ]; then
    echo "FAIL: query.sh exited with code $RC after ${ELAPSED}s"
    exit 1
fi
if [ -z "$(printf '%s' "$OUT" | tr -d '[:space:]')" ]; then
    echo "FAIL: query.sh returned no output (${ELAPSED}s)"
    exit 1
fi
if printf '%s' "$OUT" | grep -Eq '^\[ERROR\]|Failed to generate answer|Qdrant is unreachable'; then
    echo "FAIL: query.sh reported an error (${ELAPSED}s)"
    exit 1
fi
if ! printf '%s' "$OUT" | grep -Eq -- "$EXPECT"; then
    echo "FAIL: output did not match /$EXPECT/ (${ELAPSED}s)"
    exit 1
fi

echo "PASS: output matched /$EXPECT/ in ${ELAPSED}s"
exit 0
