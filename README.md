# RAG System - Private Document Intelligence

A complete, self-hosted Retrieval-Augmented Generation (RAG) system designed for offline deployment on resource-constrained hardware. Query your private documents using local LLMs with advanced retrieval techniques.

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20Debian-orange.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-green.svg)

## Why This Project?

Beyond the marketing that tends to blur understanding: **AI is a fantastic piece
of software — but it is still software.** Not every question needs an
ultra-fast answer served from a giant datacenter behind a paid subscription. A
great many everyday needs — *"what does this contract say about the deposit?"*,
*"summarize this report"*, *"find every document that mentions X"* — are perfectly
ordinary information-retrieval tasks that a modest local machine can handle on its
own, privately and for free.

So this project set out to answer a concrete question: **how far can you get with a
*local* AI running on an entry-level PC**, for simple, real-world jobs like a RAG?

> **What is a RAG?** *Retrieval-Augmented Generation.* Instead of asking a model to
> answer from its own memory (where it may invent things), you first **retrieve**
> the passages most relevant to the question from *your own* documents, then hand
> them to the model as context. The answer is **grounded in your data** and can
> cite it, rather than being made up. The retrieval half is where most of the
> quality lives — which is the whole point below.

It was also, honestly, a way to **learn**. Building this meant getting hands-on with
a lot of the technology around modern AI — embeddings, vector databases, hybrid
search, rerankers, model quantization, on-demand model serving — and, above all,
understanding that **the pre-processing of the source data is what decides whether
the whole thing is any good.** Chunking, parsing, OCR, how you structure and clean
the reference corpus: that groundwork matters far more to relevance and performance
than any single clever model. This repo is the result of chasing that lesson.

What it's designed for:

- **Complete Privacy**: 100% offline operation, no data leaves your machine
- **Low-Resource Deployment**: Runs on Raspberry Pi 4/5, mini-PCs, or any system with 4GB+ RAM
- **Production-Ready**: Battle-tested on DietPi/Debian systems
- **Advanced Retrieval**: Hybrid search, reranking, CRAG, and more

### The test machine

Everything here is developed and benchmarked on a deliberately **modest,
second-hand office PC** — not a workstation, not a GPU rig:

| Component | Spec |
|-----------|------|
| Machine | Dell OptiPlex 3070 (refurbished small-form-factor desktop) |
| CPU | Intel Core i5-9500T — 6 cores / 6 threads, 2.2 GHz (3.7 GHz boost), **35 W** low-power |
| RAM | 16 GB |
| Storage | 234 GB NVMe SSD |
| GPU | **None** — everything runs on CPU |
| OS | Debian 13 (trixie) / DietPi, headless |
| Swap | 8 GB file (safety net for peaks) |

If it runs comfortably here, it runs on most things. The numbers quoted throughout
this README come from this exact box.

## Why DietPi?

This project was developed and tested primarily on [DietPi](https://dietpi.com/), a highly optimized Debian-based OS for single-board computers (SBCs). DietPi was chosen because:

| Reason | Benefit |
|--------|---------|
| **Minimal footprint** | ~400MB base install vs 2GB+ for standard Debian |
| **Optimized for SBCs** | Pre-configured for Raspberry Pi, Odroid, etc. |
| **Software catalog** | Easy Docker installation via `dietpi-software` |
| **RAM efficiency** | Critical when running LLMs + vector DB on 4-8GB |
| **Headless optimized** | Perfect for server deployments |

### Compatibility with Other Systems

**This project works on any Debian-based Linux distribution:**

- ✅ Debian 11/12 (Bullseye/Bookworm)
- ✅ Ubuntu 22.04/24.04 LTS
- ✅ Raspberry Pi OS (64-bit)
- ✅ DietPi (all supported devices)
- ✅ Linux Mint, Pop!_OS, etc.

For non-DietPi systems, simply:
1. Install Docker manually: `curl -fsSL https://get.docker.com | sh`
2. Adjust data directories in the scripts (default: `/mnt/dietpi_userdata/`)

## Features

### Document Processing
- **20+ File Formats**: PDF, DOCX, XLSX, PPTX, HTML, Markdown, CSV, JSON, XML, and more
- **Smart Chunking**: Semantic-aware document splitting
- **OCR Support**: Tesseract with French + English language packs
- **Legacy Formats**: Microsoft Word 97-2003 (.doc) via antiword
- **CSV Dual Mode**: Structured + natural language representations
- **Web Crawling**: Ingest entire websites with depth control

### Retrieval & Search
- **Hybrid Search**: Dense (semantic) + Sparse (BM25/Splade) vectors
- **Native RRF Fusion**: Reciprocal Rank Fusion in Qdrant
- **HyDE**: Hypothetical Document Embeddings
- **Multi-Pass Retrieval**: Query expansion and rewriting
- **FlashRank Reranking**: Fast neural reranking

### Generation & Quality
- **Map/Reduce Summarization**: Handle documents of any length
- **Extraction Mode**: Structured data extraction from documents
- **Self-Reflection**: Answer verification for high-stakes queries
- **CRAG**: Corrective RAG with web search fallback
- **Citations**: Source attribution in responses
- **RAGAS Evaluation**: Built-in quality metrics

### Optimization
- **CPU Score Profiling**: Automatic hardware detection and tuning
- **Adaptive Models**: Embedding model selection based on RAM
- **Qdrant Low-Memory Mode**: Disk-based storage for systems <8GB RAM
- **Tiered Performance**: Quick/Default/Deep query modes
- **TurboQuant+ KV Cache**: Chat tiers use compressed KV cache (K q8_0, V turbo3) — 2.75× smaller cache, ~9% faster decoding, ~1% perplexity cost
- **Query Caching**: Query-level response cache with TTL

## Quick Start

### Prerequisites

- Linux (Debian/Ubuntu/DietPi)
- 4GB+ RAM (8GB+ recommended)
- 20GB+ free disk space
- **Docker** — this project **does require Docker**: the vector database (Qdrant)
  and the private web search (SearXNG) each run as a Docker container. You install
  Docker itself once (on DietPi: `sudo dietpi-software` → search "docker" → select
  *Docker Compose*; elsewhere: `curl -fsSL https://get.docker.com | sh`). The setup
  script below checks it's there and tells you exactly what to do if it isn't.

### Installation

> **You do not need to know anything about AI, embeddings, or document
> processing to install this.** The setup scripts do all the heavy lifting for
> you — they download and configure Docker containers (Qdrant, SearXNG), pull the
> language models and the embedding models, install every Python dependency, and
> write all the config. You run four commands and wait; there is nothing to tune
> by hand to get a working system.

```bash
# Clone the repository
git clone https://github.com/olivierolejniczak/Rag4DietPI.git
cd Rag4DietPI

# Run the setup scripts (as root or with sudo). Each is self-contained and
# downloads + configures its part; you don't edit anything in between.
sudo bash setup-rag-core.sh          # Qdrant + SearXNG containers, system deps
sudo bash setup-rag-llm-backend.sh   # llama-swap + llama.cpp, downloads the models
sudo bash setup-rag-ingest.sh        # document parsing/embedding pipeline
sudo bash setup-rag-query.sh         # query pipeline + wrappers

# Verify installation
./status.sh
```

### Basic Usage

```bash
# Ingest documents
./ingest.sh ./documents/

# Query your documents
./query.sh "What are the main topics in my documents?"

# Web-only search (no local documents)
./query.sh --web-only "Latest news about AI"

# RAG-only (retrieval without LLM)
./query.sh --rag-only "project deadlines"

# Full mode (all features enabled)
./query.sh --full "Summarize the contract terms"
```

### Advanced Features

```bash
# Summarize a long document (map/reduce, its own wrapper)
./summarize.sh ./documents/report.pdf
./summarize.sh ./documents/report.pdf focus on financial data

# Extract structured data (its own wrapper)
./extract.sh ./documents/team.pdf "list all people and their roles"

# Ingest a website (crawl depth/pages come from config.env)
./ingest.sh --url https://example.com

# Tiered performance (fastest → deepest)
./query.sh --ultrafast "simple question"     # 1.5B tier, single pass, ~25s
./query.sh "normal query"                     # adaptive cascade (default)
./query.sh --full "complex analysis"          # 4B tier + CRAG, ~3-5min
```

### Browsing sources and folders

Documents are stored one collection per top-level folder. List them, or browse
the sub-folder tree of a source (deterministic, no LLM) — useful for facts that
live in the directory structure rather than in document text:

```bash
# List available --source values
./query.sh --list-sources

# List a source's sub-folders with file counts (pair with --source)
./query.sh --source contracts --list-folders

# Cap the depth (e.g. 3 path segments) for a summary view
./query.sh --source contracts --list-folders 3
```

## Command reference

### `ingest.sh` — building the index

```
./ingest.sh [options] [path]
```

| Option | Effect |
|--------|--------|
| *(no path)* | Ingest the default `DOCUMENTS_DIR` (`config.env`). |
| `path` | Ingest a single file **or** a directory (recursed). |
| `--url URL` | **Web ingest** — crawl a website and index its pages instead of local files. Crawl scope comes from `config.env`: `WEB_CRAWLER_MAX_PAGES` (default 50), `WEB_CRAWLER_MAX_DEPTH` (3), `WEB_CRAWLER_DELAY` (1.0s, polite rate-limit). |
| `--force` | Re-process **every** file, ignoring the "already ingested" dedup check. Use after changing chunking/parsing settings. |
| `--recreate` | **Delete and recreate** the target collection before ingesting (clean rebuild). |
| `--formats` | Print the full list of supported input formats and exit. |
| `--debug` | Verbose parsing/chunking output. |

**One collection per source folder.** Each top-level folder under `DOCUMENTS_DIR`
becomes its own Qdrant collection, named `documents__<slug>` (e.g.
`documents__maisons`, `documents__contracts`). This keeps sources isolated so a
query can be scoped to one of them with `query.sh --source <name>` — and so
rebuilding one source never touches the others.

**Document lifecycle (CDC §4.4).** A directory ingest also syncs the index with
the files on disk. Identical files are indexed once and all their paths are kept
in the passage payload (`paths`); near-duplicates are flagged, not removed. A
renamed file gets its path updated without new embeddings (its points move to
the new folder's collection when needed). A file deleted from disk has its
passages and tracking removed, and the query cache is cleared. Each passage also
stores `content_hash`, `parser_version`, `chunker_version`, and
`embedding_model`; citations show the short version, page, section, and chunk
number. Failed files are listed with their reason at the end of the run and are
retried on the next ingest. OCR files are counted separately, and low-confidence
OCR output (less text than `OCR_MIN_CHARS`, default 100 characters) is listed
for review.

**What gets parsed (20+ formats).** PDF, DOCX, legacy `.doc` (via antiword),
PPTX, XLSX, RTF, ODT; plain `txt/md/html`; structured `csv/tsv/json/xml`; email
`eml/msg`; and image OCR (Tesseract, **French + English** packs). CSVs are indexed
in **dual mode** — the raw structured rows *and* a natural-language rendering of
each row (`CSV_NL_LANG=fr`) — so tabular data is retrievable by meaning, not just
exact cell matches. Chunking defaults: `CHUNK_SIZE=700`, `CHUNK_OVERLAP=50`.

Every chunk is embedded **twice**: a dense vector from the configured FastEmbed
model (`FASTEMBED_MODEL`; setup picks `bge-small-en-v1.5` 384-d under 8GB RAM,
`bge-base-en-v1.5` 768-d for 8–16GB, `bge-large-en-v1.5` 1024-d above that, and
any FastEmbed model such as `intfloat/multilingual-e5-large` can be set for a
multilingual corpus) and a sparse SPLADE vector (`prithivida/Splade_PP_en_v1`)
for lexical/keyword matching. Both live in the same collection so hybrid search
can fuse them at query time.

### `query.sh` — asking questions

```
./query.sh [mode] [options] 'your question'
```

By default `query.sh` runs an **adaptive cascade** (multi-level, multi-model): it
starts cheap and only escalates if the retrieved evidence isn't good enough,
swapping up to a bigger model tier as it climbs. This is the "multi-level, multi
model" core — you pay for a big model only when a question actually needs it.

#### How the cascade decides to "level up"

The system doesn't blindly run every stage. Between levels it stops and asks
*"is this good enough yet?"* using two cheap, automatic checks — no extra LLM call
and no human in the loop:

1. **Before answering — is the retrieved evidence relevant enough?**
   After each retrieval stage the system scores the chunks it found with the
   FlashRank cross-encoder relevance score (0..1: a relevant top chunk is about
   0.7–0.9, off-topic about 0.0), adjusted by how many of the question's own
   identifying words appear in the top evidence. If that score clears the bar
   (`ESCALATE_CONFIDENCE_MIN`, default **0.30**), the evidence is judged
   sufficient and the cascade stops climbing. If it's below the bar, the system
   escalates to the next, more expensive retrieval level
   (**RAG → +multi-pass query rewriting → +web search → full**), keeping the best
   result found so far at each step. This scoring gate uses the cross-encoder
   even when `RERANK_ENABLED=false`; set `ADAPTIVE_GATE_RERANK_ENABLED=false` to
   skip it and use the lexical confidence fallback instead.

2. **After answering — is the answer actually grounded in that evidence?**
   Once the model drafts an answer, a **grounding check** (the `REFLECTION_ENABLED`
   feature) measures what fraction of the answer's sentences are genuinely supported
   by the retrieved text. If that groundedness is below `REFLECTION_CONFIDENCE_THRESHOLD`
   (default **0.7**) — i.e. the answer looks partly invented — the system doesn't
   just retry the same model; it **regenerates with the next model tier up**
   (`quick → default → deep`), up to `REFLECTION_MAX_RETRIES` times. And if the
   answer amounts to *"I couldn't find this"*, it forces one jump straight to the
   full tier before giving up.

In short: **relevance of the evidence gates *whether to retrieve harder*, and
groundedness of the answer gates *whether to think harder with a bigger model*.**
Every threshold above is a tunable in `config.env`, so you can make the system more
eager to escalate (higher quality, slower) or more frugal (faster, cheaper).

**Modes (pick the entry point):**

| Mode | What it does | Rough time |
|------|--------------|-----------|
| *(default)* | Adaptive cascade: cache → RAG → multipass → web → full, gated by retrieval relevance. | varies |
| `--rag-only` | Retrieval only, **no LLM** — returns the matching chunks. | ~3s |
| `--ultrafast` | Single pass, minimal features, 1.5B tier. | ~25s |
| `--full` | All features + CRAG web fallback, deepest (4B) tier. | ~3–5min |
| `--web-only` | Bypass local documents, answer from web search. | ~30s |

**Options (tune the run):**

| Option | Effect |
|--------|--------|
| `--max-tier N` | Cap cascade escalation: `0`=RAG only, `1`=+multipass, `2`=+web, `3`=full. Bounds worst-case latency. |
| `--no-adaptive` | Disable the cascade — single pass in the current mode. |
| `--multipass` | Force multi-pass retrieval (query rewriting/expansion). |
| `--citations` | Append a **Sources** list (source attribution) to the answer. |
| `--source NAME` | Restrict retrieval to one top-level documents folder (its `documents__<slug>` collection). |
| `--list-sources` | List available `--source` names and exit. |
| `--list-folders [DEPTH]` | List a source's sub-folder tree with file counts (deterministic, no LLM); pair with `--source`. |
| `--no-memory` | Ignore conversation memory for this query. |
| `--no-cache` / `--clear-cache` | Skip the query cache / wipe it. |
| `--whitelist-add TERM`, `--whitelist-show`, `--whitelist-auto` | Manage the spellcheck whitelist (protect proper nouns from "correction"). |
| `--debug` | Show the full pipeline trace (retrieval scores, tier decisions, timings). |

**The multi-model tiers** are served on demand by llama-swap (see
[Architecture](#architecture)); at most one is resident at a time:

| Entry point | llama-swap model | GGUF |
|-------------|------------------|------|
| `--ultrafast` | `rag-quick` | qwen2.5-1.5b-instruct |
| default cascade | `rag-default` | qwen2.5-3b-instruct |
| `--full` (or top of cascade) | `rag-deep` | Qwen3-4B-Instruct-2507 |

### Companion wrappers

```bash
./summarize.sh <document> [focus request]   # map/reduce summary of a long doc
./extract.sh   <document> "what to extract" # structured extraction
./status.sh                                  # health of Qdrant / llama-swap / SearXNG
./monitor.sh                                 # live dashboard
./cache-stats.sh                             # query-cache hit stats
```

### Experimental: agentic deep tier (`agentic-query.sh`)

`query.sh`'s `--full` (deep) tier always runs the same fixed sequence:
classify → decompose → HyDE/stepback → hybrid retrieval → rerank → CRAG web
fallback → reflection. `agentic-query.sh` is a parallel, opt-in clone that
lets the model itself decide, ReAct-style, whether to call
`retrieve_documents` / `web_search` or just answer — instead of always
running that fixed sequence. It never touches `query.sh` or its pipeline;
if the agentic loop fails for any reason (missing dependency, backend
error, step budget exhausted with no answer) it transparently falls back
to the exact same fixed pipeline `query.sh --full` uses.

```bash
./setup-rag-agentic-query.sh "$PROJECT_DIR"   # generates agentic-query.sh + lib/agentic_deep.py
AGENTIC_DEEP_ENABLED=true ./agentic-query.sh --full "your question"
# or force it per-call regardless of config.env:
./agentic-query.sh --full --agentic "your question"
```

**Gate now disabled by default (`all`).** Two same-corpus comparisons — 18
questions (factual/comparative/procedural/multi-hop) then 6 more
(conceptual/opinion) — found the agentic loop matches or beats the fixed
pipeline's answer quality on *every* category tested, with 0/24
fallback-to-fixed across both runs. The only real cost is latency: faster
than the fixed pipeline on factual, ~1.3x on conceptual/opinion, but 2–3x on
comparative/procedural/multi-hop (one outlier took 400+ seconds). `all`
means accepting that latency hit on those three categories in exchange for
consistently better answers everywhere. Narrow `AGENTIC_GATE_CATEGORIES` back
to a subset (e.g. `factual,conceptual,opinion`) if the deep tier needs to
stay latency-bounded — comma-separated subset of
`factual,conceptual,procedural,comparative,opinion`:

```bash
./agentic-query.sh --full --gate-categories factual,conceptual,opinion "..."   # narrower / faster
```

| Config knob | Default | Effect |
|---|---|---|
| `AGENTIC_DEEP_ENABLED` | `false` | Master switch; `--full` uses the fixed pipeline when `false`. |
| `AGENTIC_MAX_STEPS` | `4` | Max tool-call steps before the loop must produce a final answer. |
| `AGENTIC_GATE_CATEGORIES` | `all` | Categories routed to the loop; others fall back to the fixed pipeline. `all` disables the gate. |

This stays off by default and is not merged into `query.sh` — it's a
standalone experiment you opt into per-call or via `config.env`.

### Remote ingestion (LAN API)

`ingest.sh` is normally CLI-only, run on the box itself. `setup-rag-ingest-api.sh`
generates `lib/ingest_api.py` (FastAPI) and installs it as `rag-ingest-api.service`,
binding `0.0.0.0:8090` so any device on the LAN can trigger ingestion and poll job
status/logs, without touching the CLI workflow. Every job shells out to the real
`./ingest.sh` as a subprocess — the API never reimplements ingestion logic, so the
CLI and the API can never drift apart.

```bash
sudo ./setup-rag-ingest-api.sh "$PROJECT_DIR"   # generates lib/ingest_api.py + rag-ingest-api.service
```

**Test lab only: no authentication, no TLS, no rate limiting, by design.**
Anyone who can reach the host on the LAN can trigger ingestion or read job logs.
Don't expose this port beyond a trusted LAN.

Endpoints:

| Endpoint | Body / params | Effect |
|---|---|---|
| `POST /ingest` | `{"path": "subdir/under/documents"}` or `{"url": "https://..."}`, optional `"force"`/`"recreate"` (bool) | Maps straight to `ingest.sh`'s real flags (`--force`, `--recreate`, `--url`, or a path). `path` is resolved under `DOCUMENTS_DIR` and rejected if it escapes it. |
| `POST /ingest/upload` | multipart file(s), optional `force`/`recreate` query params | Stages uploaded files under `DOCUMENTS_DIR/_api_uploads/<job_id>/`, then ingests that folder. |
| `GET /status/{job_id}` | — | `{"status": "running"\|"done"\|"failed", "cmd": [...], "log_tail": "..."}` |
| `GET /jobs` | — | List of all tracked jobs (in-memory only — a service restart clears history). |

```bash
curl -X POST http://<host>:8090/ingest -H 'Content-Type: application/json' \
     -d '{"path": "reports", "force": true}'
curl http://<host>:8090/status/<job_id>
```

| Config knob | Default | Effect |
|---|---|---|
| `INGEST_API_PORT` | `8090` | Port the service binds on (`0.0.0.0`). |

Runs as root (same as `ingest.sh` itself — `DOCUMENTS_DIR` defaults to `/root/documents`),
with standard systemd hardening (`NoNewPrivileges`, `PrivateTmp`, etc.) short of
`ProtectHome`, which would block that root-owned documents directory.

#### How it works under the hood

`lib/ingest_api.py` is a small FastAPI app with no persistence layer — it exists
purely to translate HTTP requests into `subprocess.Popen(["./ingest.sh", ...])`
calls and track the result:

- **Job execution.** Each accepted request builds an argument list that mirrors
  `ingest.sh`'s real CLI flags exactly (`--force`, `--recreate`, `--url <url>`, or
  a resolved path) and launches it as a detached subprocess with stdout/stderr
  redirected to `logs/ingest-<job_id>.log`. The API never calls into
  `lib/ingest_main.py` or any other pipeline code directly — the CLI script is
  the only entry point, by design, so there is exactly one ingestion code path
  to maintain and test.
- **Job tracking.** A `job_id` (short UUID) maps to the `Popen` handle, the
  command that was run, and the log path, held in a single in-memory dict
  guarded by a lock. `GET /status/{job_id}` calls `proc.poll()` live to report
  `running`/`done`/`failed`, plus the last ~8KB of the log file. Nothing is
  written to disk beyond the log itself, so job history does not survive a
  service restart — acceptable for a lab tool where jobs are short-lived and
  reproducible (just re-POST the same request).
- **Path safety.** The `path` field in `POST /ingest` is resolved relative to
  `DOCUMENTS_DIR` (read from `config.env`, same as `ingest.sh`) and rejected
  with `400` if it's absolute or if `Path.resolve()` walks it outside that
  directory (e.g. `"../../etc"` or `"/etc/passwd"`) — this is what stops a LAN
  client from pointing ingestion at arbitrary filesystem paths.
- **Upload mode.** `POST /ingest/upload` doesn't reuse the `path` field at all;
  uploaded files are written to a fresh `DOCUMENTS_DIR/_api_uploads/<job_id>/`
  directory (filenames stripped of any path components first) and *that*
  directory is what gets passed to `ingest.sh` — so uploaded content is always
  confined to a directory the API itself created.

**How this was tested.** Hitting `127.0.0.1` only proves the process is alive,
not that it's reachable as a LAN service, so verification used a throwaway
Docker container (`docker run curlimages/curl ...`) on the existing `docker0`
bridge — a genuinely separate network namespace with its own IP — sending
requests to the host's real LAN address (e.g. `192.168.x.x:8090`) instead of
loopback. That exercised the full path a real device on the LAN would take:
routing through the kernel, past `iptables`/`nft` (checked for anything that
might silently drop the port), into the `0.0.0.0`-bound service. From that
"remote" container: health check, a real `POST /ingest` job that ran the
actual pipeline end-to-end, `GET /status` + `GET /jobs` polling, a multipart
`POST /ingest/upload`, and both path-escape payloads correctly rejected with
`400`. Every collection/log file created by these test runs was deleted
afterward so no test artifacts remain in the corpus.

`status.sh` reports this service too (`Ingest API (LAN, opt-in): OK (:8090)`,
or `not installed` if `setup-rag-ingest-api.sh` hasn't been run yet).

### Remote querying (LAN web UI)

`query.sh` is normally CLI-only, run on the box itself. `setup-rag-query-ui.sh`
generates `lib/query_ui.py` (FastAPI) and installs it as `rag-query-ui.service`,
binding `0.0.0.0:8091` so any device on the LAN can ask questions from a browser
instead of SSHing in. Every question shells out to the real `./query.sh` as a
subprocess — the UI never reimplements the query pipeline, so the CLI and the
UI can never drift apart.

```bash
sudo ./setup-rag-query-ui.sh "$PROJECT_DIR"   # generates lib/query_ui.py + rag-query-ui.service
```

**Test lab only: no authentication, no TLS, no rate limiting, by design.**
Anyone who can reach the host on the LAN can submit queries. Don't expose this
port beyond a trusted LAN.

Open `http://<host>:8091/` from any LAN device for a single-page form (question
box, mode selector, optional `--source` filter). Or call it directly:

| Endpoint | Body / params | Effect |
|---|---|---|
| `GET /` | — | Serves the HTML page. |
| `POST /api/query` | `{"question": "...", "mode": "default", "source": ""}` | Runs `./query.sh [--mode] [--source ...] "question"` and returns `{"output": "..."}` (the CLI's full stdout, including sources). |

```bash
curl -X POST http://<host>:8091/api/query -H 'Content-Type: application/json' \
     -d '{"question": "what is X?", "mode": "rag-only"}'
```

`mode` must be one of `default`, `rag-only`, `web-only`, `ultrafast`, `full` —
same names as the `query.sh` flags, minus the `--`.

| Config knob | Default | Effect |
|---|---|---|
| `QUERY_UI_PORT` | `8091` | Port the service binds on (`0.0.0.0`). |
| `QUERY_UI_TIMEOUT` | `300` | Seconds before a request gives up on `query.sh` (raise this if you use `--full` a lot). |

Requests block until `query.sh` exits or the timeout is hit — there is no
streaming and no job queue, unlike the ingest API. That's fine for a
single-user LAN tool, but a slow `--full` query ties up that request for its
full duration.

`status.sh` reports this service too (`Query UI (LAN, opt-in): OK (:8091)`,
or `not installed` if `setup-rag-query-ui.sh` hasn't been run yet).

## Performance (measured on the test machine)

All figures are on the [OptiPlex 3070 / i5-9500T / 16 GB / CPU-only](#the-test-machine)
box described above — no GPU. Treat them as order-of-magnitude, not guarantees.

| Operation | Throughput / latency | Notes |
|-----------|----------------------|-------|
| **Ingestion** | **~1.9 chunks/second** | End-to-end (parse + dense + SPLADE embed + upsert). **SPLADE sparse embedding dominates** the time; dense embedding (measured with the bge-base profile) is cheap by comparison. |
| Ingesting ~5,600 chunks | ~45–50 min | e.g. the live `documents__maisons` collection holds **5,589** points. |
| **Retrieval only** (`--rag-only`) | **~3 s / query** | Hybrid dense+sparse search + Qdrant RRF fusion over the collection. |
| **End-to-end answer** (`--ultrafast`, 1.5B) | **~25 s / query** | Includes generation; produces a correct, grounded answer (French corpus). |
| End-to-end answer (`--full`, 4B + CRAG) | minutes | Deepest tier, optional web fallback. |
| Reranking (optional pass, if `RERANK_ENABLED=true`) | **+~6 s / query** | ~1000× the raw retrieval cost, and it *lowered* accuracy in benchmarks — hence off by default (see below). The adaptive gate still uses the cross-encoder for scoring unless `ADAPTIVE_GATE_RERANK_ENABLED=false`. |
| **TurboQuant+ KV cache** (`rag-default`, ctx 8192, CPU) | KV **288 → 105 MiB**, decode **8.93 → 9.73 tok/s** | Measured with a real 1322-token prompt (3-run median, temp 0). Cache is K q8_0 + V turbo3. Perplexity +1.0% (6.31 → 6.37); full end-to-end queries were within noise (27–77 s before and after). |

The practical takeaway: **retrieval is fast and cheap; the LLM is the slow part**,
which is exactly why the cascade tries to answer at the smallest tier that works
and only escalates when it must.

## Retrieval quality (public benchmarks)

Measured 2026-12-29 on the same CPU-only box, **validation split only**
(MIRACL-FR 93 queries, MIRACL-EN 253, MultiHop-RAG 690 scored), metric
nDCG@10, public datasets, no personal data. Each row changes one thing.

| Config | MIRACL-FR | MIRACL-EN | MultiHop-RAG |
|--------|-----------|-----------|--------------|
| V2.0 baseline: `bge-base` + SPLADE + RRF | 0.526 | 0.793 | 0.717 |
| V2.1: `multilingual-e5-large` + SPLADE | 0.681 | 0.810 | 0.715 |
| **V2.2: V2.1 + French dense weight (`fr=4`)** | **0.768** | 0.807 | 0.714 |
| V2.2 + `--chunk-size 2000` (long articles) | n/a | n/a | **0.731** |

- **French: +0.242** nDCG@10 over the baseline (95 % CI +0.183 to +0.309). This
  is the only large gain.
- English and MultiHop-RAG: no demonstrated difference vs the baseline
  (EN +0.014, CI −0.0003 to +0.028; MH −0.003, CI −0.014 to +0.007).
- Larger chunks on long-article corpora: +0.017 on MultiHop-RAG
  (CI +0.005 to +0.029). Costs more RAM at ingestion (8.3 GiB peak observed).
- Retrieval-only latency p95 for V2.2 (warm, machine shared): 0.40 s (FR),
  0.31 s (EN), 0.52 s (MultiHop). Query-process RSS peaks at 2.4 GiB, against
  1.5 GiB for the baseline.
- One-shot held-out test (2026-12-15): MIRACL-FR 0.737, MIRACL-EN 0.818,
  MultiHop-RAG 0.738.
- **Known weak point: citations.** The share of answers whose citations check
  out is about 0.48 with the 3B model, well below our 95 % target. Treat
  cited sources as hints, not proof.

**Measurement noise.** Qdrant's server-side RRF is not deterministic: replaying the
same English validation run six times gave nDCG@10 between 0.802 and 0.810 and
identical rankings for only 50 to 66 of 253 queries. The client-side weighted RRF
used for V2.2 is deterministic. Differences of about 0.005 against the
server-side baseline (English and MultiHop-RAG rows above) are therefore within
noise; only the French gain is clearly above it.

**Optional reranker (off by default).** Reranking the top results with
`BAAI/bge-reranker-v2-m3` (MIT, ONNX int8) improved nDCG@10 on the validation
split, at a latency cost on this CPU:

| Top-N reranked | MIRACL-FR | MIRACL-EN | Added latency (p50) |
|----------------|-----------|-----------|---------------------|
| none (V2.2) | 0.768 | 0.807 | 0 |
| 5 | 0.783 (not significant) | 0.843 | 1.7 s |
| 10 | 0.804 | 0.847 | 4 s |
| 20 | 0.817 | 0.865 | 8.5 s |

Not tested with the reranker: MultiHop-RAG and answer citations.

Enable the V2.2 retrieval stack with these `config.env` settings, then
re-ingest (the embedding model and dimension change):

```
FASTEMBED_MODEL=intfloat/multilingual-e5-large
EMBEDDING_DIMENSION=1024
RAH_QUERY_PREFIX="query: "
RAH_PASSAGE_PREFIX="passage: "
RAH_LANG_WEIGHTS=fr=4
RAH_QUANTIZE=int8
```

These flags are off by default. The throughput table above was not
re-measured with this stack.

## Try it on a public dataset

You don't need private documents to exercise the system. Here's an end-to-end
walkthrough on a **public documentary corpus** — the Project Gutenberg plain-text
of a few classic books — touching every major ingest and query option.

```bash
# 1) Grab a small public corpus (public-domain books, plain text) into a folder
mkdir -p ./documents/gutenberg
curl -L https://www.gutenberg.org/files/1342/1342-0.txt  -o ./documents/gutenberg/pride-and-prejudice.txt   # Austen
curl -L https://www.gutenberg.org/files/11/11-0.txt      -o ./documents/gutenberg/alice-in-wonderland.txt   # Carroll
curl -L https://www.gutenberg.org/files/84/84-0.txt      -o ./documents/gutenberg/frankenstein.txt          # Shelley

# 2) Ingest it. As a top-level folder it becomes its own collection: documents__gutenberg
./ingest.sh ./documents/gutenberg            # first pass
./ingest.sh --recreate ./documents/gutenberg # clean rebuild if you re-tune chunking
./ingest.sh --formats                        # (aside) see every supported format

# 3) Confirm the source is registered and browse its structure
./query.sh --list-sources
./query.sh --source gutenberg --list-folders

# 4) Retrieval only — no LLM, just see what the hybrid search pulls (~3s)
./query.sh --rag-only --source gutenberg "the monster and its creator"

# 5) Fast grounded answer at the smallest tier (~25s)
./query.sh --ultrafast --source gutenberg "Who is Elizabeth Bennet and what is she like?"

# 6) Default adaptive cascade (citations are on by default)
./query.sh --source gutenberg "How does Alice get to Wonderland?"

# 7) Bound the work explicitly (cap escalation) and force multi-pass retrieval
./query.sh --max-tier 1 --multipass --source gutenberg "themes of ambition and consequence in Frankenstein"

# 8) Deepest tier + web fallback (slow, needs SearXNG up)
./query.sh --full --source gutenberg "Compare the narrators of these three novels"

# 9) Companion tools on a single file
./summarize.sh ./documents/gutenberg/frankenstein.txt focus on the creature's motivation
./extract.sh   ./documents/gutenberg/pride-and-prejudice.txt "list the main characters and their relationships"

# 10) Web ingest (a different source entirely) — crawl a site into its own collection
./ingest.sh --url https://www.gutenberg.org/ebooks/author/68
```

> Note: the shipped embedding + SPLADE models are English-only, so this English
> corpus is an ideal demo. For a French/other-language corpus, expect retrieval
> quality to drop until a multilingual embedding model is wired in.

## System Requirements

Embeddings use FastEmbed. Setup picks the dense model from the RAM budget:
`bge-small-en-v1.5` (384 dim) under 8GB, `bge-base-en-v1.5` (768 dim) for
8–16GB, and `bge-large-en-v1.5` (1024 dim) above that. The model is fixed in
`FASTEMBED_MODEL` so the vector space stays consistent after setup; changing it
later needs a re-ingest (`./ingest.sh --recreate`). Only the LLM tiers that fit
the RAM budget are downloaded.

### Minimum (4GB RAM)
- LLM tiers: `rag-quick` only (qwen2.5-1.5b-instruct)
- Batch size: 32
- Swap: 4GB recommended

### Recommended (8GB RAM)
- LLM tiers: `rag-quick` + `rag-default` (qwen2.5-3b-instruct)
- Batch size: 64

### Optimal (16GB+ RAM)
- LLM tiers: `rag-quick` + `rag-default` + `rag-deep` (Qwen3-4B-Instruct-2507)
- Batch size: 96

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      RAG System                              │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ llama-swap  │  │   Qdrant    │  │      SearXNG        │ │
│  │ +llama.cpp  │  │ (Vectors)   │  │   (Web Search)      │ │
│  │  :11434     │  │  :6333      │  │      :8085          │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────┐│
│  │                 Python RAG Pipeline                      ││
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   ││
│  │  │ Ingest   │ │ Hybrid   │ │ Rerank   │ │ Generate │   ││
│  │  │ +Chunk   │→│ Search   │→│ +CRAG    │→│ +Reflect │   ││
│  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘   ││
│  └─────────────────────────────────────────────────────────┘│
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │  FastEmbed  │  │  FlashRank  │  │   Unstructured.io   │ │
│  │ (Embeddings)│  │ (Reranking) │  │  (Doc Parsing)      │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

**LLM backend — llama-swap + llama.cpp.** The system talks to an OpenAI-compatible
API on `:11434` served by [llama-swap](https://github.com/mostlygeek/llama-swap),
which hot-swaps `llama-server` (llama.cpp) instances on demand. The three query
tiers map to three models, loaded only when used and unloaded after a TTL:

| Entry point | llama-swap model | GGUF (Q4_K_M) |
|-------------|------------------|---------------|
| `--ultrafast`         | `rag-quick`   | qwen2.5-1.5b-instruct |
| default cascade       | `rag-default` | qwen2.5-3b-instruct   |
| `--full` / top of cascade | `rag-deep` | Qwen3-4B-Instruct-2507 |

Which models are downloaded depends on the available RAM budget (total RAM minus
a reserve): the 1.5b is always fetched; the 3b and 4b are added only if they fit.
Embeddings use FastEmbed with the model set in `FASTEMBED_MODEL` (see System
Requirements above for the RAM profile choices). llama-swap serves the same
model as `rag-embed`, a dormant fallback for when FastEmbed is unavailable:
`intfloat/multilingual-e5-large` (1024-d, mean pooling) when `FASTEMBED_MODEL`
is that model, otherwise `bge-base-en-v1.5` (768-d, CLS pooling). `rag-embed`
also uses `RAH_QUERY_PREFIX`, so its query vector stays in the index space.
The query code rejects a fallback vector whose dimension differs from
`EMBEDDING_DIMENSION`, so a mismatch cannot corrupt search.

**TurboQuant+ KV cache.** The chat tiers (`rag-quick`, `rag-default`, `rag-deep`)
run the [TheTom/llama-cpp-turboquant](https://github.com/TheTom/turboquant_plus)
llama.cpp fork, built by `setup-rag-llm-backend.sh` in
`/usr/local/src/llama-cpp-turboquant`. Each chat tier uses `-ctk q8_0 -ctv turbo3`:
keys stay at 8-bit, values use TurboQuant 3-bit. This cuts the KV cache about
2.75× (288 → 105 MiB at ctx 8192 on the 3B model) and raises decode speed about
9% with about +1% perplexity. Compressing the keys to 3 bits or fewer breaks the
answers (perplexity jumps to 242 or more), so the keys stay at q8_0. `rag-embed`
stays on the upstream `llama-server` binary. If the fork is missing, the
installer clones and builds it; first setup takes several extra minutes.

**Low memory footprint by design.** Because llama-swap loads a model only on the
first request that needs it and unloads it after an idle TTL, at most one LLM is
resident at a time — so the three tiers cost the RAM of the *largest one in use*,
not the sum. On a constrained box this is what makes multiple model tiers
affordable at all.

### llama-swap web console

llama-swap ships a built-in web UI at **`http://<host>:11434/ui/`** — a zero-cost
way to operate and test the backend without touching the CLI:

- **Models** — see which tier is currently loaded/unloaded, load or evict a model
  on demand.
- **Playground** — a chat panel to try each model (`rag-quick` / `rag-default` /
  `rag-deep`) directly and eyeball quality/speed before wiring it into a query.
- **Activity** — per-request logging: prompt/generation token counts and timing
  for every call the pipeline makes.
- **Performance metrics** — graphical throughput (tokens/sec) and latency per
  request, handy for comparing tiers on your hardware.
- **Logs** — live upstream `llama-server` + proxy logs, so a slow or failed
  generation is diagnosable in the browser.

### Services & endpoints

Once the stack is up (`./status.sh`), these endpoints are available from any
device on the LAN (replace `<host>` with the machine's LAN IP, for example
`192.168.1.180`):

| Service | URL | Purpose |
|---------|-----|---------|
| **llama-swap** — UI | `http://<host>:11434/ui/` | Models, playground, activity, metrics, logs |
| **llama-swap** — API | `http://<host>:11434/v1` | OpenAI-compatible API the pipeline calls |
| **Qdrant** — dashboard | `http://<host>:6333/dashboard` | Browse collections/points, run queries |
| **Qdrant** — REST / gRPC | `http://<host>:6333` / `:6334` | Vector DB API (gRPC is the fast path) |
| **SearXNG** | `http://<host>:8085` | Private metasearch for web-fallback (CRAG) |
| **llama-server** | *internal, dynamic port* | llama.cpp workers — spawned/torn down by llama-swap on `127.0.0.1`, not exposed directly |

**Demo mode: no authentication.** Qdrant, llama-swap and SearXNG listen on
`0.0.0.0` with no authentication, so any device on the LAN can use them. Allow TCP
ports `6333`, `6334`, `11434` and `8085` in the host firewall. Do not expose these
ports to the internet.

Ports come from `config.env` (`QDRANT_HOST`, `SEARXNG_URL`, `LLM_API_BASE`); the
table shows the defaults. The `llama-server` worker port is assigned dynamically
by llama-swap per model — to find the one in use, open the console **Logs** tab
(`:11434/ui/`, the upstream line shows `--port <N>`) or run
`journalctl -u rag-llm.service -f`. You normally never call it directly; go
through the llama-swap API on `:11434`.

## Configuration

All settings are in `config.env`. Key options:

```bash
# Models (example values; setup-rag-core.sh picks these from RAM/CPU)
LLM_MODEL=qwen2.5:3b
FASTEMBED_MODEL=BAAI/bge-base-en-v1.5

# Performance
QDRANT_BATCH_SIZE=64
CHUNK_SIZE=600
DEFAULT_TOP_K=6

# Parent/child chunking (opt-in; re-ingest with --force after changing)
PARENT_CHUNKING_ENABLED=false
PARENT_MAX_CHARS=4000
PARENT_EXPANSION_ENABLED=false

# Features (enable/disable)
HYBRID_SEARCH_MODE=native
RERANK_ENABLED=false
ADAPTIVE_GATE_RERANK_ENABLED=true
CRAG_ENABLED=false
REFLECTION_ENABLED=true
CITATIONS_ENABLED=true   # append a Sources list to each answer

# Reranker (cross-encoder used by the adaptive gate)
RERANK_MODEL=rank-T5-flan
RERANK_CACHE_DIR=./cache/flashrank   # persistent cache (not /tmp)

# Table-structure parsing for PDFs (opt-in, can be slow)
TABLE_STRUCTURE_ENABLED=false
TABLE_STRUCTURE_MAX_FILE_MB=20
TABLE_STRUCTURE_GUARD_MULTIPLIER=8
TABLE_STRUCTURE_GUARD_MAX_IMAGES=50

# Cache
QUERY_CACHE_ENABLED=true
QUERY_CACHE_TTL=3600
```

### Why those feature defaults? (in plain terms)

You don't have to touch any of these to get a good system — they already ship the
way that worked best when actually measured on this machine (see the opt-in
[`benchmark/`](benchmark/) harness). Here's what each one does, without the jargon:

| Setting | Default | In plain terms |
|---------|---------|----------------|
| `HYBRID_SEARCH_MODE` | `native` | The system searches two ways at once — by **meaning** and by **exact keywords** — and has to merge the two result lists. `native` means the database (Qdrant) does that merging itself, which is the fast way. **Leave it on.** |
| `RERANK_ENABLED` | `false` | An optional extra step that re-sorts the search results with a second, heavier model. It sounds helpful, but in testing it **made answers slightly *worse* while making every query dramatically slower** (seconds instead of milliseconds). So it's **off**. Only turn it on if you test your own documents and see it actually help. This controls the post-retrieval re-rank pass only. |
| `ADAPTIVE_GATE_RERANK_ENABLED` | `true` | The adaptive cascade uses the same FlashRank cross-encoder to score evidence at each tier, even when `RERANK_ENABLED=false`. Set it to `false` to skip that scoring call and fall back to the lexical heuristic. |
| `CRAG_ENABLED` | `false` | "If my own documents don't have the answer, go search the **web** instead." Useful sometimes, but it makes queries slower and depends on an internet search working well — so it's **off by default** to keep things fast and fully offline. You can switch it on for a single question with `--full`. |
| `REFLECTION_ENABLED` | `true` | A quick **self-check**: after writing an answer, the system verifies the answer is really backed by your documents and isn't made up. If it looks shaky, it automatically **retries with a smarter (bigger) model** instead of trusting the first draft. It's cheap and catches hallucinations, so it's **on** — the one quality feature worth having by default. |

### The built-in web search (SearXNG)

When web fallback is used (`--full` or `CRAG_ENABLED=true`), the system does **not**
call Google's or Bing's paid APIs directly. Instead it runs its own private copy of
**[SearXNG](https://github.com/searxng/searxng)** — a self-hosted "metasearch"
engine — in a Docker container. SearXNG forwards the question to several public
search engines, collects the results, and hands them back with **no API keys, no
tracking, and no account**. The setup script installs and configures it for you;
the defaults it ships with are:

| SearXNG default | Value | Meaning |
|-----------------|-------|---------|
| Search engines | Google, DuckDuckGo, Bing, Wikipedia | Where web results are gathered from. |
| Result format | HTML **+ JSON** | JSON is enabled so the RAG pipeline can read results programmatically. |
| Default language | `fr-FR` | Matches the French-first use case (`ANSWER_LANG=fr`); change it to your language. |
| Safe search | `0` (off) | No result filtering. |
| Rate limiter | off | Demo setup: any LAN device can query this instance. |
| Port | `8085` (host) → `8080` (container) | Reachable on the LAN at `http://<host>:8085`. |

All of this lives in `setup-rag-core.sh` and is written once to
`settings.yml`; you never have to configure a search provider by hand.

## Scripts Reference

| Script | Description |
|--------|-------------|
| `setup-rag-core.sh` | Install core dependencies (Docker, Qdrant, SearXNG) |
| `setup-rag-llm-backend.sh` | Migrate LLM backend from Ollama to llama-swap + llama.cpp; builds the TurboQuant+ llama-server fork for the chat tiers |
| `setup-rag-ingest.sh` | Create document ingestion pipeline |
| `setup-rag-query.sh` | Create query processing pipeline |
| `setup-rag-agentic-query.sh` | Create the experimental agentic deep-tier variant (`agentic-query.sh`) |
| `setup-rag-ingest-api.sh` | Install the LAN-reachable HTTP ingest API (`rag-ingest-api.service`) |
| `setup-rag-query-ui.sh` | Install the LAN-reachable query web UI (`rag-query-ui.service`) |
| `setup-rag-backup.sh` | Backup and restore utilities |
| `ingest.sh` | Ingest documents |
| `query.sh` | Query the system |
| `agentic-query.sh` | Experimental: `query.sh` clone where the deep tier can use a ReAct-style loop instead of the fixed pipeline |
| `status.sh` | Check system status |
| `smoke-test.sh` | Run one known question end to end through `./query.sh` and check the answer |
| `monitor.sh` | Real-time monitoring dashboard |
| `evaluate.sh` | Run RAGAS quality evaluation |
| `backup.sh` | Create backup |
| `restore.sh` | Restore from backup |

## Comparison with Similar Projects

| Feature | This Project | PrivateGPT | LocalGPT | LightRAG |
|---------|-------------|------------|----------|----------|
| Hybrid Search | ✅ Native | ❌ | ✅ | ✅ |
| Low-RAM Optimization | ✅ | ⚠️ | ❌ | ❌ |
| French OCR | ✅ | ❌ | ❌ | ❌ |
| CRAG Web Fallback | ✅ | ❌ | ❌ | ❌ |
| Map/Reduce Summary | ✅ | ❌ | ❌ | ❌ |
| Self-Reflection | ✅ | ❌ | ✅ | ❌ |
| SBC/ARM Support | ✅ | ⚠️ | ❌ | ❌ |
| Runs on Docker | ✅ Qdrant + SearXNG (plain `docker run`, no compose file) | ✅ | ✅ | ✅ |

## Troubleshooting

### Quick live check

Run one known question through the full pipeline and check the answer:

```bash
./smoke-test.sh                 # full default query, with the query cache off
./smoke-test.sh --rag-only      # retrieval only, no LLM (faster)
SMOKE_QUERY='...' SMOKE_EXPECT='regex' ./smoke-test.sh
```

It prints `PASS` and exits 0 when the answer matches. Otherwise it prints
`FAIL` and exits 1. Stage timings print to stderr with `RAH_TIMINGS=true`:

```bash
RAH_TIMINGS=true ./query.sh --no-cache 'your question'
# [TIMING] retrieval 17.4s | generation 66.6s | total 84.0s
```

### Out of Memory (OOM)

```bash
# Check swap
free -h

# Create swap if needed
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# Make permanent
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### Qdrant Not Starting

> `systemctl status qdrant` reports `could not be found` / `inactive` — that is
> expected. Qdrant runs as the Docker container `qdrant`, not as a systemd unit.
> Use `docker ps` and `docker logs qdrant`.

```bash
# Check container logs
docker logs qdrant

# Verify data directory permissions
sudo chmod 777 /mnt/dietpi_userdata/qdrant
```

### LLM backend (llama-swap) not responding

At start, `rag-llm.service` runs `/var/lib/rag-llm/warmup.sh` in the background.
It preloads `rag-default` (chat) and `rag-embed` so the first query skips the
cold model load. Check `/var/lib/rag-llm/warmup.log` for `chat warm` / `embed warm`.
The default chat model stays loaded for 30 minutes after its last use
(`ttl: 1800` in `llama-swap.yaml`).

```bash
# Service logs
journalctl -u rag-llm.service -n 50

# Is the proxy up and which models are exposed?
curl -sf http://127.0.0.1:11434/v1/models | python3 -m json.tool

# Re-run the backend setup (idempotent)
sudo bash setup-rag-llm-backend.sh

# Check disk space (GGUF models live in /var/lib/rag-llm/models)
df -h
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## License

MIT License - See [LICENSE](LICENSE) for details.

## Acknowledgments

- [llama.cpp](https://github.com/ggml-org/llama.cpp) - Local LLM inference (CPU)
- [TurboQuant+ fork](https://github.com/TheTom/turboquant_plus) - KV cache compression (K q8_0 + V turbo3) for the chat tiers
- [llama-swap](https://github.com/mostlygeek/llama-swap) - On-demand model hot-swap proxy
- [Qdrant](https://qdrant.tech/) - Vector database
- [FastEmbed](https://github.com/qdrant/fastembed) - Fast embeddings
- [Unstructured.io](https://unstructured.io/) - Document parsing
- [FlashRank](https://github.com/PrithivirajDamodaran/FlashRank) - Neural reranking
- [btop](https://github.com/aristocratos/btop) - Resource monitor; handy for watching CPU/RAM during ingest and query
- [DietPi](https://dietpi.com/) - Optimized Linux for SBCs
