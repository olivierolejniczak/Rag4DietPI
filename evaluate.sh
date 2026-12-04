#!/bin/bash
# evaluate.sh - RAG System web Quality Evaluation
#
# RAGAS-style evaluation for:
#   - Single queries (real-time quality feedback)
#   - Batch evaluation (generated test questions)
#   - Client-ready reports
#
# Usage:
#   ./evaluate.sh --query "what is ninjarmm?"    # Evaluate single query
#   ./evaluate.sh --generate 10                   # Generate 10 test questions
#   ./evaluate.sh --report                        # Run batch evaluation

cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

# Colors
G='\033[1;32m'; R='\033[1;31m'; Y='\033[1;33m'; B='\033[1;34m'; N='\033[0m'

# Defaults
GENERATE=0
REPORT=false
SINGLE_QUERY=""
DATASET="${RAGAS_DATASET_PATH:-./cache/ragas_test.json}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --query|-q) SINGLE_QUERY="$2"; shift 2 ;;
        --generate|-g) GENERATE="${2:-10}"; shift 2 ;;
        --report|-r) REPORT=true; shift ;;
        --dataset|-d) DATASET="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: ./evaluate.sh [options]"
            echo ""
            echo "Options:"
            echo "  --query, -q TEXT    Evaluate a single query with RAGAS metrics"
            echo "  --generate, -g N    Generate N test questions from documents"
            echo "  --report, -r        Run batch evaluation on test dataset"
            echo "  --dataset, -d PATH  Use custom test dataset"
            echo ""
            echo "Examples:"
            echo "  ./evaluate.sh --query 'what is ninjarmm?'"
            echo "  ./evaluate.sh --generate 10 --report"
            exit 0
            ;;
        *) shift ;;
    esac
done

echo "============================================"
echo " RAG System web - Quality Evaluation"
echo "============================================"
echo ""

# Single Query Evaluation
if [ -n "$SINGLE_QUERY" ]; then
    echo -e "${B}Evaluating:${N} $SINGLE_QUERY"
    echo ""
    
    python3 << EOFPY
import sys, os, json, subprocess, re

def run_rag_query(query):
    """Run RAG query and capture output"""
    # RAG-only for context
    rag = subprocess.run(['./query.sh', '--rag-only', query],
                         capture_output=True, text=True, timeout=60)
    contexts = rag.stdout.strip()
    
    # Full query for answer
    full = subprocess.run(['./query.sh', query],
                          capture_output=True, text=True, timeout=180)
    answer = full.stdout.strip()
    
    # Extract sources
    sources = []
    for line in contexts.split('\n'):
        if any(ext in line for ext in ['.pdf', '.docx', '.txt', '.csv', '.pptx']):
            src = re.search(r'[\w\-\.]+\.(pdf|docx|txt|csv|pptx|xlsx)', line)
            if src:
                sources.append(src.group(0))
    
    return contexts, answer, list(set(sources))[:5]

def compute_metrics(query, answer, contexts):
    """Compute RAGAS-style metrics"""
    q_words = set(query.lower().split())
    a_words = set(answer.lower().split())
    c_words = set(contexts.lower().split())
    
    # Context Precision: query terms in context
    q_in_c = len(q_words & c_words) / max(len(q_words), 1)
    ctx_precision = min(1.0, q_in_c * 1.5)
    
    # Answer Relevancy: query terms addressed + length check
    q_in_a = len(q_words & a_words) / max(len(q_words), 1)
    length_ok = 1.0 if len(answer) > 100 else 0.5
    ans_relevancy = min(1.0, q_in_a * 1.2 + 0.2 * length_ok)
    
    # Faithfulness: answer grounded in context
    a_in_c = len(a_words & c_words) / max(len(a_words), 1)
    faithfulness = min(1.0, a_in_c * 1.3)
    
    overall = (ctx_precision + ans_relevancy + faithfulness) / 3
    
    return {
        'context_precision': round(ctx_precision, 2),
        'answer_relevancy': round(ans_relevancy, 2),
        'faithfulness': round(faithfulness, 2),
        'overall': round(overall, 2)
    }

def color(score):
    if score >= 0.8: return '\033[1;32m'
    elif score >= 0.5: return '\033[1;33m'
    return '\033[1;31m'

# Run
query = """$SINGLE_QUERY"""
print("[1/3] Running RAG query...")
contexts, answer, sources = run_rag_query(query)

print("[2/3] Computing metrics...")
m = compute_metrics(query, answer, contexts)

print("[3/3] Results:")
print("")
print("=" * 50)
print(" RAGAS Evaluation Results")
print("=" * 50)
print("")
print("Metrics:")
print(f"  Context Precision: {color(m['context_precision'])}{m['context_precision']:.2f}\033[0m")
print(f"  Answer Relevancy:  {color(m['answer_relevancy'])}{m['answer_relevancy']:.2f}\033[0m")
print(f"  Faithfulness:      {color(m['faithfulness'])}{m['faithfulness']:.2f}\033[0m")
print("")
print(f"  Overall Score:     {color(m['overall'])}{m['overall']:.2f}\033[0m")
print("")

threshold = float(os.environ.get('RAGAS_SLA_THRESHOLD', '0.80'))
if m['overall'] >= threshold:
    print(f"\033[1;32mSLA Status: PASSED (>= {threshold})\033[0m")
else:
    print(f"\033[1;31mSLA Status: FAILED (< {threshold})\033[0m")

print("")
print("-" * 50)
print("Sources:")
for i, s in enumerate(sources, 1):
    print(f"  [{i}] {s}")

print("")
print("-" * 50)
print("Answer:")
print(f"  {answer[:400]}{'...' if len(answer) > 400 else ''}")
print("")
EOFPY
    exit $?
fi

# Generate Test Questions
if [ "$GENERATE" -gt 0 ]; then
    echo -e "${B}Generating $GENERATE test questions...${N}"
    python3 ./lib/ragas_eval.py --generate "$GENERATE" --output "$DATASET"
    echo ""
fi

# Batch Evaluation
if [ "$REPORT" = true ]; then
    if [ ! -f "$DATASET" ]; then
        echo -e "${R}[ERROR]${N} Dataset not found: $DATASET"
        echo "Generate with: ./evaluate.sh --generate 10"
        exit 1
    fi
    echo -e "${B}Running batch evaluation...${N}"
    python3 ./lib/ragas_eval.py --evaluate "$DATASET"
fi

# Default help
if [ "$GENERATE" -eq 0 ] && [ "$REPORT" = false ] && [ -z "$SINGLE_QUERY" ]; then
    echo "Usage: ./evaluate.sh [options]"
    echo ""
    echo "  --query 'question'    Evaluate single query"
    echo "  --generate N          Generate N test questions"
    echo "  --report              Run batch evaluation"
    echo ""
    echo "Examples:"
    echo "  ./evaluate.sh --query 'what is ninjarmm?'"
    echo "  ./evaluate.sh --generate 5 --report"
fi
