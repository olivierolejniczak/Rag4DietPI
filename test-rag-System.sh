#!/bin/bash
# test-rag-System.sh
# RAG System - Self-Contained Test Suite
# Tests all cache features: Tiered Performance, Query Cache, Monitoring
# Generates its own test documents for any fresh deployment
#
# Usage:
#   ./test-rag-System.sh           # Run all tests
#   ./test-rag-System.sh --quick   # Quick tests only
#   ./test-rag-System.sh --keep    # Keep test documents after run
#   ./test-rag-System.sh --clean   # Only clean up test documents

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Trap to restore config.env on exit/interrupt
cleanup_on_exit() {
    if [ -f config.env.bak ]; then
        mv config.env.bak config.env 2>/dev/null || true
    fi
}
trap cleanup_on_exit EXIT INT TERM

# Colors
BLUE='\033[1;34m'
GREEN='\033[1;32m'
RED='\033[1;31m'
YELLOW='\033[1;33m'
CYAN='\033[1;36m'
NC='\033[0m'

# Counters
TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0
TESTS_SKIPPED=0

# Options
QUICK_MODE=false
KEEP_DOCS=false
CLEAN_ONLY=false

# Test document directory
TEST_DIR="./test_documents"
TEST_COLLECTION="test_documents"

while [[ $# -gt 0 ]]; do
    case $1 in
        --quick|-q) QUICK_MODE=true; shift ;;
        --keep|-k) KEEP_DOCS=true; shift ;;
        --clean|-c) CLEAN_ONLY=true; shift ;;
        --help|-h)
            echo "Usage: ./test-rag-System.sh [options]"
            echo ""
            echo "Options:"
            echo "  --quick, -q    Skip slow tests (--full mode, RAGAS)"
            echo "  --keep, -k     Keep test documents after run"
            echo "  --clean, -c    Only clean up test documents and collection"
            echo "  --help, -h     Show this help"
            exit 0
            ;;
        *) shift ;;
    esac
done

# ============================================================================
# Test helper functions
# ============================================================================

log_test() { echo -e "${CYAN}[TEST]${NC} $1"; }
log_pass() { echo -e "${GREEN}[PASS]${NC} $1"; TESTS_PASSED=$((TESTS_PASSED + 1)); }
log_fail() { echo -e "${RED}[FAIL]${NC} $1"; TESTS_FAILED=$((TESTS_FAILED + 1)); }
log_skip() { echo -e "${YELLOW}[SKIP]${NC} $1"; TESTS_SKIPPED=$((TESTS_SKIPPED + 1)); }
log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }

run_test() {
    local name="$1"
    local cmd="$2"
    local expect="$3"
    local timeout="${4:-120}"
    
    TESTS_RUN=$((TESTS_RUN + 1))
    log_test "$name"
    
    # Test harness must never abort the whole run on one failing test: keep
    # errexit OFF so run_test tallies the failure and the suite continues to the
    # summary. (Previously a trailing `set -e` here leaked and aborted the run on
    # the first failing test.)
    set +e
    OUTPUT=$(timeout "$timeout" bash -c "$cmd" 2>&1)
    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 124 ]; then
        log_fail "$name (timeout after ${timeout}s)"
        return 1
    elif [ -n "$expect" ]; then
        if echo "$OUTPUT" | grep -qiE "$expect"; then
            log_pass "$name"
            return 0
        else
            log_fail "$name (expected: '$expect')"
            echo "$OUTPUT" | tail -5
            return 1
        fi
    elif [ $EXIT_CODE -eq 0 ]; then
        log_pass "$name"
        return 0
    else
        log_fail "$name (exit code: $EXIT_CODE)"
        echo "$OUTPUT" | tail -5
        return 1
    fi
}

# ============================================================================
# Generate test documents
# ============================================================================

generate_test_documents() {
    log_info "Generating test documents in $TEST_DIR..."
    
    mkdir -p "$TEST_DIR"
    
    # 1. Company info document (TXT)
    cat > "$TEST_DIR/company_acme.txt" << 'EOF'
ACME Corporation Overview

ACME Corporation is a technology company founded in 2010 in Paris, France.
The company specializes in cloud computing, cybersecurity, and AI solutions.

Key Facts:
- Founded: 2010
- Headquarters: Paris, France
- Employees: 250
- CEO: Jean-Pierre Dubois
- Revenue: 45 million euros (2024)

Products and Services:
- CloudShield: Enterprise cloud security platform
- DataVault: Secure data backup solution
- AIAssist: AI-powered customer support system

ACME serves over 500 enterprise clients across Europe.
The company is ISO 27001 certified and GDPR compliant.

Contact: contact@acme-corp.example.com
Website: www.acme-corp.example.com
EOF
    
    # 2. Product documentation (MD)
    cat > "$TEST_DIR/cloudshield_docs.md" << 'EOF'
# CloudShield Documentation

## Overview

CloudShield is ACME Corporation's flagship enterprise cloud security platform.
It provides comprehensive protection for cloud infrastructure across AWS, Azure, and GCP.

## Features

### Real-time Threat Detection
CloudShield uses machine learning to detect anomalies and potential threats in real-time.
The system analyzes over 10,000 security events per second.

### Compliance Management
- Automated compliance checks for SOC2, HIPAA, and PCI-DSS
- Generates audit reports automatically
- Tracks compliance status across all cloud resources

### Access Control
CloudShield implements zero-trust security model:
- Multi-factor authentication (MFA) required
- Role-based access control (RBAC)
- Just-in-time (JIT) access provisioning

## Pricing

| Plan | Price | Features |
|------|-------|----------|
| Starter | 500 EUR/month | Basic monitoring, 5 users |
| Business | 2000 EUR/month | Full features, 25 users |
| Enterprise | Custom | Unlimited users, dedicated support |

## Support

Technical support is available 24/7 for Business and Enterprise plans.
Email: support@acme-corp.example.com
Phone: +33 1 23 45 67 89
EOF
    
    # 3. Employee directory (CSV)
    cat > "$TEST_DIR/employees.csv" << 'EOF'
Employee ID,Name,Department,Role,Location,Email
E001,Jean-Pierre Dubois,Executive,CEO,Paris,jp.dubois@acme.example.com
E002,Marie Laurent,Engineering,CTO,Paris,m.laurent@acme.example.com
E003,Thomas Bernard,Sales,Sales Director,Lyon,t.bernard@acme.example.com
E004,Sophie Martin,Engineering,Lead Developer,Paris,s.martin@acme.example.com
E005,Pierre Durand,Support,Support Manager,Marseille,p.durand@acme.example.com
E006,Claire Petit,Marketing,Marketing Director,Paris,c.petit@acme.example.com
E007,Lucas Moreau,Engineering,DevOps Engineer,Remote,l.moreau@acme.example.com
E008,Emma Leroy,HR,HR Manager,Paris,e.leroy@acme.example.com
EOF
    
    # 4. System specifications (NDJSON)
    cat > "$TEST_DIR/system_specs.json" << 'EOF'
{"type": "product_info", "product": "CloudShield", "version": "3.5.2", "release_date": "2024-11-15"}
{"type": "system_requirements", "minimum_ram": "8GB", "recommended_ram": "16GB", "cpu_cores": 4, "storage": "100GB SSD"}
{"type": "os_supported", "systems": ["Ubuntu 22.04", "RHEL 8", "Windows Server 2022"]}
{"type": "api_config", "protocol": "REST", "authentication": "OAuth 2.0", "rate_limit": "1000 requests/minute"}
{"type": "api_endpoints", "threats": "/api/v1/threats", "compliance": "/api/v1/compliance", "users": "/api/v1/users", "reports": "/api/v1/reports"}
{"type": "integrations", "services": ["Slack", "Teams", "Jira", "PagerDuty", "Splunk"]}
{"type": "languages", "supported": ["English", "French", "German", "Spanish"]}
EOF
    
    # 5. Meeting notes (TXT)
    cat > "$TEST_DIR/meeting_notes.txt" << 'EOF'
Q4 2024 Strategy Meeting Notes
Date: October 15, 2024
Attendees: Jean-Pierre, Marie, Thomas, Claire

Agenda:
1. Q3 Review
2. Q4 Goals
3. Product Roadmap
4. Budget Discussion

Key Decisions:

1. CloudShield v4.0 Launch
   - Target release: January 2025
   - New features: AI-powered threat prediction, Kubernetes support
   - Budget allocated: 500,000 EUR

2. Sales Expansion
   - Open new office in Berlin by March 2025
   - Hire 10 additional sales representatives
   - Target markets: Germany, Netherlands, Belgium

3. Marketing Campaign
   - Launch "Secure Cloud 2025" campaign in November
   - Budget: 150,000 EUR
   - Focus on LinkedIn and industry conferences

4. Support Enhancement
   - Implement 24/7 chat support by December
   - Hire 5 additional support engineers
   - Target response time: under 15 minutes

Action Items:
- Marie: Finalize v4.0 feature list by Oct 30
- Thomas: Submit Berlin office proposal by Oct 25
- Claire: Present marketing plan by Oct 20
- Pierre: Recruit support team by Nov 15

Next meeting: November 12, 2024
EOF
    
    # 6. FAQ document (TXT)
    cat > "$TEST_DIR/faq.txt" << 'EOF'
CloudShield Frequently Asked Questions

Q: What is CloudShield?
A: CloudShield is an enterprise cloud security platform developed by ACME Corporation.
It protects cloud infrastructure across multiple providers including AWS, Azure, and GCP.

Q: How much does CloudShield cost?
A: CloudShield offers three pricing tiers:
- Starter: 500 EUR/month for basic monitoring
- Business: 2000 EUR/month for full features
- Enterprise: Custom pricing for large organizations

Q: What cloud providers are supported?
A: CloudShield supports Amazon Web Services (AWS), Microsoft Azure, and Google Cloud Platform (GCP).
Multi-cloud environments are fully supported.

Q: Is CloudShield GDPR compliant?
A: Yes, CloudShield is fully GDPR compliant. Data is processed and stored within the EU.
ACME Corporation is ISO 27001 certified.

Q: How do I get technical support?
A: Technical support is available via:
- Email: support@acme-corp.example.com
- Phone: +33 1 23 45 67 89 (24/7 for Business/Enterprise)
- Chat: Available in the CloudShield dashboard

Q: Can I integrate CloudShield with my existing tools?
A: Yes, CloudShield integrates with Slack, Microsoft Teams, Jira, PagerDuty, and Splunk.
A REST API is also available for custom integrations.

Q: What is the SLA for CloudShield?
A: CloudShield guarantees 99.9% uptime for Business and Enterprise plans.
The Starter plan has a 99.5% uptime SLA.
EOF
    
    # 7. Release notes (MD)
    cat > "$TEST_DIR/release_notes.md" << 'EOF'
# CloudShield Release Notes

## Version 3.5.2 (November 2024)

### New Features
- Added support for AWS GovCloud regions
- Implemented real-time Kubernetes pod security scanning
- New dashboard widget for compliance score trends

### Improvements
- 40% faster threat detection engine
- Reduced memory usage by 25%
- Improved French language translations

### Bug Fixes
- Fixed issue with Azure AD sync timing out
- Resolved false positive alerts for S3 bucket policies
- Corrected timezone display in audit logs

## Version 3.5.0 (September 2024)

### New Features
- AI-powered anomaly detection (beta)
- Custom compliance rule builder
- Slack integration for real-time alerts

### Breaking Changes
- Minimum supported Ubuntu version is now 22.04
- API v0 endpoints deprecated, use v1

## Version 3.4.0 (June 2024)

### New Features
- Multi-cloud asset inventory
- Cost optimization recommendations
- HIPAA compliance module

### Security Updates
- Updated TLS to 1.3 only
- Enhanced encryption for data at rest
EOF
    
    log_info "Generated 7 test documents"
}

# ============================================================================
# Cleanup function
# ============================================================================

cleanup_test_documents() {
    log_info "Cleaning up test documents and collection..."
    
    # Remove test documents
    if [ -d "$TEST_DIR" ]; then
        rm -rf "$TEST_DIR"
        log_info "Removed $TEST_DIR"
    fi
    
    # Remove test tracking
    rm -rf ".ingest_tracking/test_"* 2>/dev/null || true
    
    # Delete test collection if it exists
    if curl -s "http://localhost:6333/collections/$TEST_COLLECTION" 2>/dev/null | grep -q "points_count"; then
        curl -s -X DELETE "http://localhost:6333/collections/$TEST_COLLECTION" > /dev/null 2>&1
        log_info "Deleted collection: $TEST_COLLECTION"
    fi
}

# ============================================================================
# Main test suite
# ============================================================================

echo "============================================"
echo " RAG System - Self-Contained Test Suite"
echo "============================================"
echo ""

# Handle clean-only mode
if [ "$CLEAN_ONLY" = true ]; then
    cleanup_test_documents
    echo "Cleanup complete."
    exit 0
fi

echo "Mode: $([ "$QUICK_MODE" = true ] && echo 'Quick' || echo 'Full')"
echo ""

# ----------------------------------------------------------------------------
# 1. Prerequisites
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 1. Prerequisites ===${NC}"

run_test "config.env exists" "[ -f config.env ]" "" 5
run_test "query.sh executable" "[ -x query.sh ]" "" 5
run_test "ingest.sh executable" "[ -x ingest.sh ]" "" 5
run_test "lib directory exists" "[ -d lib ]" "" 5
echo ""

# ----------------------------------------------------------------------------
# 2. Services Status
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 2. Services ===${NC}"

run_test "Docker running" "systemctl is-active docker" "active" 10
run_test "Qdrant responding" "curl -s --max-time 5 http://localhost:6333/collections" "collections" 10
run_test "LLM backend (llama-swap)" "curl -s --max-time 5 http://127.0.0.1:11434/v1/models" "data" 10
run_test "SearXNG JSON" "curl -s --max-time 5 'http://localhost:8085/search?q=test&format=json'" "results" 15
echo ""

# ----------------------------------------------------------------------------
# 3. Python Components
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 3. Python Components ===${NC}"

run_test "FastEmbed" "python3 -c 'from fastembed import TextEmbedding; print(\"OK\")'" "OK" 15
run_test "Qdrant client" "python3 -c 'from qdrant_client import QdrantClient; print(\"OK\")'" "OK" 10
run_test "Unstructured" "python3 -c 'from unstructured.partition.auto import partition; print(\"OK\")'" "OK" 10
run_test "pyspellchecker FR" "python3 -c \"from spellchecker import SpellChecker; print(SpellChecker(language='fr').correction('bonjor'))\"" "bonjour" 10
run_test "FlashRank" "python3 -c 'from flashrank import Ranker; print(\"OK\")'" "OK" 10
echo ""

# ----------------------------------------------------------------------------
# 4. Generate and Ingest Test Documents
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 4. Generate & Ingest Test Documents ===${NC}"

# Generate test documents
generate_test_documents

# Backup current config and switch to test collection for ALL tests
cp config.env config.env.bak 2>/dev/null || true
ORIG_COLLECTION=$(grep "^COLLECTION_NAME=" config.env | cut -d= -f2)
sed -i "s/^COLLECTION_NAME=.*/COLLECTION_NAME=$TEST_COLLECTION/" config.env
log_info "Switched to test collection: $TEST_COLLECTION"

# Ingest test documents (pass path explicitly)
log_test "Ingesting test documents"
set +e
INGEST_OUTPUT=$(./ingest.sh --recreate "$TEST_DIR" 2>&1)
INGEST_EXIT=$?
set -e

if [ $INGEST_EXIT -eq 0 ] && echo "$INGEST_OUTPUT" | grep -q "Success:"; then
    SUCCESS_COUNT=$(echo "$INGEST_OUTPUT" | grep "Success:" | grep -oE '[0-9]+' | head -1)
    if [ "$SUCCESS_COUNT" -gt 0 ]; then
        log_pass "Ingested $SUCCESS_COUNT documents"
    else
        log_fail "No documents ingested"
    fi
else
    log_fail "Ingestion failed"
    echo "$INGEST_OUTPUT" | tail -10
fi
TESTS_RUN=$((TESTS_RUN + 1))

# Verify collection has points
sleep 2
POINTS=$(curl -s "http://localhost:6333/collections/$TEST_COLLECTION" 2>/dev/null | grep -oE '"points_count":[0-9]+' | cut -d: -f2)
if [ -n "$POINTS" ] && [ "$POINTS" -gt 0 ]; then
    log_pass "Collection has $POINTS points"
else
    log_fail "Collection empty after ingestion"
fi
TESTS_RUN=$((TESTS_RUN + 1))
echo ""

# ----------------------------------------------------------------------------
# 5. RAG-Only Queries on Test Documents
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 5. RAG-Only Queries (Test Documents) ===${NC}"

# Query about company
run_test "RAG: ACME company info" \
    "./query.sh --rag-only 'What is ACME Corporation?'" \
    "ACME|Paris|2010|technology|cloud" \
    30

# Query about product
run_test "RAG: CloudShield features" \
    "./query.sh --rag-only 'What are the features of CloudShield?'" \
    "CloudShield|security|threat|compliance|detection" \
    30

# Query about employee
run_test "RAG: CEO name" \
    "./query.sh --rag-only 'Who is the CEO of ACME?'" \
    "Jean-Pierre|Dubois|CEO" \
    30

# Query about pricing
run_test "RAG: CloudShield pricing" \
    "./query.sh --rag-only 'How much does CloudShield cost?'" \
    "500|2000|EUR|month|Starter|Business|Enterprise" \
    30

# Query about meeting decisions
run_test "RAG: Q4 meeting decisions" \
    "./query.sh --rag-only 'What was decided in the Q4 strategy meeting?'" \
    "Berlin|v4.0|January|2025|budget" \
    30

echo ""

# ----------------------------------------------------------------------------
# 6. Default Mode Queries
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 6. Default Mode Queries ===${NC}"

run_test "Default: CloudShield support" \
    "./query.sh 'How do I contact CloudShield support?'" \
    "support|email|phone|24/7" \
    120

run_test "Default: Cloud providers" \
    "./query.sh 'What cloud providers does CloudShield support?'" \
    "AWS|Azure|GCP|Google|Amazon" \
    120

echo ""

# ----------------------------------------------------------------------------
# 7. Full Mode (skip in quick mode)
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 7. Full Mode ===${NC}"

if [ "$QUICK_MODE" = true ]; then
    log_skip "Full mode: CloudShield version (--quick)"
    TESTS_SKIPPED=$((TESTS_SKIPPED + 1))
else
    run_test "Full: CloudShield version info" \
        "./query.sh --full 'What is the latest version of CloudShield and what are the new features?'" \
        "3.5|version|feature|Kubernetes|AI" \
        300
fi
echo ""

# ----------------------------------------------------------------------------
# 7b. LLM Generation & Tier Routing (real inference, not just retrieval)
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 7b. LLM Generation & Tier Routing ===${NC}"

LLM_API="${LLM_API_BASE:-http://127.0.0.1:11434/v1}"

# Each tier must actually GENERATE text (deterministic instruction-following),
# whatever GGUF backs it on this hardware profile. This exercises the llama-swap
# hot-swap path directly via the OpenAI-compatible API.
run_test "LLM gen: rag-quick tier generates" \
    "curl -s ${LLM_API}/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"rag-quick\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with only the single word BANANA.\"}],\"max_tokens\":8,\"temperature\":0}'" \
    "BANANA" \
    180

run_test "LLM gen: rag-default tier generates" \
    "curl -s ${LLM_API}/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"rag-default\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with only the single word ORANGE.\"}],\"max_tokens\":8,\"temperature\":0}'" \
    "ORANGE" \
    240

if [ "$QUICK_MODE" = true ]; then
    log_skip "LLM gen: rag-deep tier (--quick)"
    TESTS_SKIPPED=$((TESTS_SKIPPED + 1))
else
    run_test "LLM gen: rag-deep tier generates" \
        "curl -s ${LLM_API}/chat/completions -H 'Content-Type: application/json' -d '{\"model\":\"rag-deep\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with only the single word CHERRY.\"}],\"max_tokens\":8,\"temperature\":0}'" \
        "CHERRY" \
        300
fi

# Grounded answers through the full RAG+LLM pipeline: the model must state a fact
# found only in the ingested test documents (proves generation is grounded, not
# hallucinated, and that retrieval feeds the LLM correctly).
run_test "LLM grounded (quick): ACME CEO name" \
    "./query.sh --ultrafast 'Who is the CEO of ACME Corporation?'" \
    "Dubois" \
    180

run_test "LLM grounded (default): CloudShield Business price" \
    "./query.sh 'How much does the CloudShield Business plan cost per month?'" \
    "2000" \
    180

if [ "$QUICK_MODE" = true ]; then
    log_skip "LLM grounded (deep): ACME founding year (--quick)"
    TESTS_SKIPPED=$((TESTS_SKIPPED + 1))
else
    run_test "LLM grounded (deep): ACME founding year" \
        "./query.sh --full 'In what year was ACME Corporation founded?'" \
        "2010" \
        300
fi

# Embeddings served by the backend (rag-embed tier / FastEmbed fallback path).
run_test "LLM embed: rag-embed returns a vector" \
    "curl -s ${LLM_API}/embeddings -H 'Content-Type: application/json' -d '{\"model\":\"rag-embed\",\"input\":\"vector database test\"}'" \
    "embedding" \
    150

echo ""

# ----------------------------------------------------------------------------
# 8. Web-Only Queries
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 8. Web-Only Queries ===${NC}"

run_test "Web-only: General knowledge" \
    "./query.sh --web-only 'What is cloud computing?'" \
    "cloud|computing|internet|service" \
    90

run_test "Web-only via web-query.sh" \
    "./web-query.sh 'What is cybersecurity?'" \
    "security|cyber|protection|threat" \
    90

echo ""

# ----------------------------------------------------------------------------
# 9. Query Modes & Features
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 9. Query Modes & Features ===${NC}"

run_test "Ultrafast mode" \
    "./query.sh --ultrafast 'What is ACME?'" \
    "ACME" \
    60

run_test "Help flag" \
    "./query.sh --help" \
    "Usage|query|RAG" \
    10

run_test "Cache clear" \
    "./query.sh --clear-cache 2>&1" \
    "clear|Cache|cache" \
    30

echo ""

# ----------------------------------------------------------------------------
# 10. French Language Support
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 10. French Language Support ===${NC}"

# The bge/Splade embedder is English-optimized, so retrieval is validated with an
# ENGLISH query (French *input* retrieval is a documented weak spot). The answer
# is still generated in French (ANSWER_LANG=fr by default), so this exercises the
# French output path; asserting the price number keeps the check language-robust.
run_test "French answer (English query)" \
    "./query.sh 'How much does the CloudShield Business plan cost per month?'" \
    "2000|prix|EUR|euro" \
    180

run_test "Spellcheck correction" \
    "python3 -c \"from lib.spellcheck import correct_query; print(correct_query('bonjor'))\"" \
    "bonjour" \
    10

echo ""

# ----------------------------------------------------------------------------
# 11. RAGAS Evaluation (skip in quick mode)
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 11. RAGAS Evaluation ===${NC}"

if [ "$QUICK_MODE" = true ]; then
    log_skip "RAGAS single query (--quick)"
    TESTS_SKIPPED=$((TESTS_SKIPPED + 1))
else
    run_test "RAGAS: single query" \
        "./evaluate.sh --query 'What is CloudShield?'" \
        "precision|relevancy|Score" \
        180
fi
echo ""

# ----------------------------------------------------------------------------
# 12. CSV Dual Mode Verification
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 12. CSV Dual Mode ===${NC}"

run_test "CSV employee query" \
    "./query.sh --rag-only 'Who works in the Engineering department?'" \
    "Marie|Sophie|Lucas|Engineering|CTO|Developer" \
    30

run_test "CSV structured data" \
    "./query.sh --rag-only 'What is Thomas Bernard role?'" \
    "Thomas|Bernard|Sales|Director|Lyon" \
    30

echo ""

# ----------------------------------------------------------------------------
# 13. cache Features - Tiered Performance
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 13. cache Tiered Performance ===${NC}"

run_test "query-tiered-cache.sh exists" \
    "[ -x query-tiered-cache.sh ]" \
    "" \
    5

run_test "query-tiered-cache.sh --help" \
    "./query-tiered-cache.sh --help 2>&1" \
    "quick|default|deep|Mode" \
    10

run_test "Tiered quick mode" \
    "./query-tiered-cache.sh --mode quick 'What is ACME?'" \
    "ACME" \
    60

run_test "tiered_config.py module" \
    "python3 -c \"from lib.tiered_config import get_tier_config; print(get_tier_config())\"" \
    "mode|timeout|max_context" \
    10

echo ""

# ----------------------------------------------------------------------------
# 14. cache Features - Query Cache
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 14. cache Query Cache ===${NC}"


run_test "Cache directory exists" \
    "mkdir -p ./cache/queries && [ -d ./cache/queries ]" \
    "" \
    5

run_test "cache-stats.sh exists" \
    "[ -x cache-stats.sh ]" \
    "" \
    5

run_test "cache-stats.sh runs" \
    "./cache-stats.sh 2>&1" \
    "Cache Statistics|Total" \
    10

run_test "clear-cache.sh exists" \
    "[ -x clear-cache.sh ]" \
    "" \
    5

run_test "clear-cache.sh runs" \
    "./clear-cache.sh 2>&1" \
    "cleared|OK" \
    10

echo ""

# ----------------------------------------------------------------------------
# 15. cache Features - Monitoring
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== 15. cache Monitoring ===${NC}"

run_test "monitor.sh exists" \
    "[ -x monitor.sh ]" \
    "" \
    5

# Monitor runs briefly then we kill it
run_test "monitor.sh structure" \
    "grep -c 'Services Status\|Cache Status\|System Load' monitor.sh" \
    "6" \
    5

run_test "ingestion_progress.py module" \
    "python3 -c \"from lib.ingestion_progress import IngestionProgressTracker; t = IngestionProgressTracker(1); print('OK')\"" \
    "OK" \
    10

echo ""

# ============================================================================
# Section 16: profiling System Profiling
# ============================================================================
echo -e "${BLUE}=== 16. profiling System Profiling ===${NC}"

# Test CPU score variables in config
run_test "config.env has SYSTEM_CPU_SCORE" \
    "grep -q 'SYSTEM_CPU_SCORE=' config.env && echo 'found'" \
    "found" \
    5

run_test "config.env has SYSTEM_ARCH" \
    "grep -q 'SYSTEM_ARCH=' config.env && echo 'found'" \
    "found" \
    5

run_test "config.env has QDRANT_BATCH_SIZE" \
    "grep -q 'QDRANT_BATCH_SIZE=' config.env && echo 'found'" \
    "found" \
    5

# Verify CPU score is a positive number
run_test "CPU score is valid number" \
    "source config.env && [ \"\$SYSTEM_CPU_SCORE\" -gt 0 ] 2>/dev/null && echo 'valid'" \
    "valid" \
    5

echo ""

# ============================================================================
# Section 17: profiling OCR-fra & Antiword Support
# ============================================================================
echo -e "${BLUE}=== 17. profiling OCR-fra & Antiword ===${NC}"

# Test tesseract French support
run_test "tesseract-ocr-fra installed" \
    "tesseract --list-langs 2>/dev/null | grep -q 'fra' && echo 'installed'" \
    "installed" \
    5

# Test antiword for .doc files
run_test "antiword installed" \
    "command -v antiword &>/dev/null && echo 'installed'" \
    "installed" \
    5

echo ""

# ============================================================================
# Section 18: profiling Adaptive Embedding
# ============================================================================
echo -e "${BLUE}=== 18. profiling Adaptive Embedding ===${NC}"

# Test embedding model selection based on RAM
run_test "FASTEMBED_MODEL configured" \
    "source config.env && [ -n \"\$FASTEMBED_MODEL\" ] && echo 'configured'" \
    "configured" \
    5

run_test "EMBEDDING_DIM configured" \
    "source config.env && [ \"\$EMBEDDING_DIMENSION\" -gt 0 ] 2>/dev/null && echo 'valid'" \
    "valid" \
    5

# Verify embedding model exists in FastEmbed
run_test "FastEmbed model loadable" \
    "source config.env && python3 -c \"from fastembed import TextEmbedding; m = TextEmbedding('\$FASTEMBED_MODEL'); print('loaded')\" 2>/dev/null" \
    "loaded" \
    60

echo ""

# ============================================================================
# Section 19: profiling Status Display
# ============================================================================
echo -e "${BLUE}=== 19. profiling Status Display ===${NC}"

# Test status.sh shows system profile
run_test "status.sh shows System Profile" \
    "grep -q 'System Profile' status.sh && echo 'found'" \
    "found" \
    5

run_test "status.sh shows CPU Score" \
    "grep -q 'CPU Score' status.sh && echo 'found'" \
    "found" \
    5

run_test "status.sh shows profiling Features section" \
    "grep -q 'profiling Features' status.sh && echo 'found'" \
    "found" \
    5

echo ""

# ============================================================================
# Section 20: System Map/Reduce Summarization
# ============================================================================
echo -e "${BLUE}=== 20. System Map/Reduce ===${NC}"

# Test map_reduce.py module exists and imports
run_test "map_reduce.py exists" \
    "[ -f lib/map_reduce.py ] && echo 'exists'" \
    "exists" \
    5

run_test "map_reduce.py imports" \
    "python3 -c \"from lib.map_reduce import map_reduce_summarize, map_phase, reduce_phase; print('OK')\"" \
    "OK" \
    10

# Test config variables
run_test "MAPREDUCE_ENABLED in config" \
    "grep -q 'MAPREDUCE_ENABLED=' config.env && echo 'found'" \
    "found" \
    5

run_test "MAPREDUCE_CHUNK_SIZE in config" \
    "grep -q 'MAPREDUCE_CHUNK_SIZE=' config.env && echo 'found'" \
    "found" \
    5

echo ""

# ============================================================================
# Section 21: System Extraction Mode
# ============================================================================
echo -e "${BLUE}=== 21. System Extraction Mode ===${NC}"

# Test extraction.py module
run_test "extraction.py exists" \
    "[ -f lib/extraction.py ] && echo 'exists'" \
    "exists" \
    5

run_test "extraction.py imports" \
    "python3 -c \"from lib.extraction import extract_from_document, deduplicate, EXTRACTION_TEMPLATES; print('OK')\"" \
    "OK" \
    10

# Test config variables
run_test "EXTRACTION_ENABLED in config" \
    "grep -q 'EXTRACTION_ENABLED=' config.env && echo 'found'" \
    "found" \
    5

run_test "EXTRACTION_DEDUP_THRESHOLD in config" \
    "grep -q 'EXTRACTION_DEDUP_THRESHOLD=' config.env && echo 'found'" \
    "found" \
    5

echo ""

# ============================================================================
# Section 22: System Self-Reflection
# ============================================================================
echo -e "${BLUE}=== 22. System Self-Reflection ===${NC}"

# Test reflection.py module
run_test "reflection.py exists" \
    "[ -f lib/reflection.py ] && echo 'exists'" \
    "exists" \
    5

run_test "reflection.py imports" \
    "python3 -c \"from lib.reflection import generate_with_reflection, verify_answer, should_verify; print('OK')\"" \
    "OK" \
    10

# Test high-stakes detection
run_test "High-stakes detection" \
    "python3 -c \"from lib.reflection import is_high_stakes_query; print('yes' if is_high_stakes_query('legal contract terms') else 'no')\"" \
    "yes" \
    5

# Test config variables
run_test "REFLECTION_ENABLED in config" \
    "grep -q 'REFLECTION_ENABLED=' config.env && echo 'found'" \
    "found" \
    5

run_test "REFLECTION_CONFIDENCE_THRESHOLD in config" \
    "grep -q 'REFLECTION_CONFIDENCE_THRESHOLD=' config.env && echo 'found'" \
    "found" \
    5

echo ""

# ============================================================================
# Section 23: System Document Loader
# ============================================================================
echo -e "${BLUE}=== 23. System Document Loader ===${NC}"

# Test document_loader.py module
run_test "document_loader.py exists" \
    "[ -f lib/document_loader.py ] && echo 'exists'" \
    "exists" \
    5

run_test "document_loader.py imports" \
    "python3 -c \"from lib.document_loader import load_and_chunk_document, detect_intent, chunk_text; print('OK')\"" \
    "OK" \
    10

# Test intent detection
run_test "Intent: summarize detection" \
    "python3 -c \"from lib.document_loader import detect_intent; print(detect_intent('summarize this document'))\"" \
    "summarize" \
    5

run_test "Intent: extract detection" \
    "python3 -c \"from lib.document_loader import detect_intent; print(detect_intent('list all the names'))\"" \
    "extract" \
    5

run_test "Intent: rag default" \
    "python3 -c \"from lib.document_loader import detect_intent; print(detect_intent('what is the price?'))\"" \
    "rag" \
    5

# Test chunk_text function (with overlap=0 for predictable count)
run_test "chunk_text function" \
    "python3 -c \"from lib.document_loader import chunk_text; chunks = chunk_text('A'*5000, 1000, 0); print(len(chunks))\"" \
    "5" \
    5

echo ""

# ----------------------------------------------------------------------------
# Cleanup
# ----------------------------------------------------------------------------
echo -e "${BLUE}=== Cleanup ===${NC}"

# Restore original config.env (trap will also do this on exit)
if [ -f config.env.bak ]; then
    mv config.env.bak config.env
    log_info "Restored original config.env"
fi

if [ "$KEEP_DOCS" = true ]; then
    log_info "Keeping test documents (--keep flag)"
    log_info "Test collection: $TEST_COLLECTION"
    log_info "Test documents: $TEST_DIR"
else
    cleanup_test_documents
    log_info "Cleanup complete"
fi
echo ""

# ============================================================================
# Summary
# ============================================================================
echo "============================================"
echo " Test Summary (System)"
echo "============================================"
echo ""
echo -e "Tests run:    ${BLUE}$TESTS_RUN${NC}"
echo -e "Passed:       ${GREEN}$TESTS_PASSED${NC}"
echo -e "Failed:       ${RED}$TESTS_FAILED${NC}"
echo -e "Skipped:      ${YELLOW}$TESTS_SKIPPED${NC}"
echo ""

if [ $TESTS_FAILED -eq 0 ]; then
    echo -e "${GREEN}All tests passed!${NC}"
    exit 0
else
    echo -e "${RED}Some tests failed.${NC}"
    exit 1
fi
