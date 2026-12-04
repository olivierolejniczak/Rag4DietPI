"""LAN-reachable HTTP + HTML UI for asking ./query.sh questions remotely.

Test-lab component: intentionally unauthenticated, no TLS, no rate limiting
(same posture as ingest_api.py - see README "Remote ingestion (LAN API)").
Only run this on a trusted LAN.

Every question shells out to the real ./query.sh (subprocess), so this
module NEVER reimplements the query pipeline - the CLI and the UI always
behave identically and can't drift apart. Requests block until query.sh
exits (or QUERY_UI_TIMEOUT is hit): there is no streaming and no job queue,
which is fine for a single-user LAN tool but means a slow --full query
ties up that request for its full duration.
"""
import subprocess
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _load_env_value(key: str, default: str) -> str:
    """Read KEY=value from config.env, same default query.sh falls back to."""
    config_path = PROJECT_DIR / "config.env"
    if config_path.exists():
        for line in config_path.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip()
    return default


API_PORT = int(_load_env_value("QUERY_UI_PORT", "8091"))
QUERY_TIMEOUT = int(_load_env_value("QUERY_UI_TIMEOUT", "300"))

VALID_MODES = {"default", "rag-only", "web-only", "ultrafast", "full"}

app = FastAPI(title="Rag4DietPI Query UI")


class QueryRequest(BaseModel):
    question: str
    mode: str = "default"
    source: str = ""


def _run_query(req: QueryRequest) -> str:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")
    if req.mode not in VALID_MODES:
        raise HTTPException(status_code=400, detail=f"unknown mode: {req.mode}")

    args = []
    if req.mode != "default":
        args.append(f"--{req.mode}")
    if req.source.strip():
        args += ["--source", req.source.strip()]
    args.append(question)

    try:
        result = subprocess.run(
            [str(PROJECT_DIR / "query.sh")] + args,
            cwd=str(PROJECT_DIR),
            capture_output=True,
            text=True,
            timeout=QUERY_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail=f"query.sh timed out after {QUERY_TIMEOUT}s")

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "query.sh failed").strip()[-2000:]
        raise HTTPException(status_code=500, detail=detail)

    return result.stdout


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rag4DietPI - Query</title>
<style>
  :root { color-scheme: light dark; }
  body {
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    max-width: 46rem;
    margin: 2rem auto;
    padding: 0 1rem;
    line-height: 1.4;
  }
  h1 { font-size: 1.25rem; margin-bottom: 0.25rem; }
  .subtitle { color: #888; font-size: 0.85rem; margin-bottom: 1.5rem; }
  form { display: flex; flex-direction: column; gap: 0.6rem; }
  textarea {
    font: inherit;
    padding: 0.6rem;
    resize: vertical;
    min-height: 4.5rem;
  }
  .row { display: flex; gap: 0.6rem; flex-wrap: wrap; }
  .row > * { flex: 1; min-width: 8rem; }
  select, input[type=text] { font: inherit; padding: 0.4rem; }
  button {
    font: inherit;
    padding: 0.6rem;
    cursor: pointer;
    border: 1px solid #888;
    border-radius: 0.3rem;
    background: transparent;
  }
  button:disabled { opacity: 0.5; cursor: wait; }
  pre#output {
    white-space: pre-wrap;
    word-wrap: break-word;
    background: rgba(128, 128, 128, 0.08);
    border: 1px solid rgba(128, 128, 128, 0.3);
    border-radius: 0.3rem;
    padding: 0.8rem;
    min-height: 3rem;
    margin-top: 1rem;
  }
  .status { font-size: 0.85rem; color: #888; margin-top: 0.4rem; }
  .error { color: #c0392b; }
</style>
</head>
<body>
<h1>Rag4DietPI</h1>
<div class="subtitle">Test lab only - no authentication, LAN reachable.</div>

<form id="f">
  <textarea id="question" placeholder="Ask a question..." required></textarea>
  <div class="row">
    <select id="mode">
      <option value="default">default (adaptive cascade)</option>
      <option value="rag-only">rag-only (no LLM, &lt;1s)</option>
      <option value="ultrafast">ultrafast (~30-45s)</option>
      <option value="web-only">web-only (~30s)</option>
      <option value="full">full (~3-5min)</option>
    </select>
    <input type="text" id="source" placeholder="--source (optional)">
  </div>
  <button id="submit" type="submit">Ask</button>
  <div class="status" id="status"></div>
</form>

<pre id="output"></pre>

<script>
const form = document.getElementById('f');
const submitBtn = document.getElementById('submit');
const statusEl = document.getElementById('status');
const outputEl = document.getElementById('output');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = document.getElementById('question').value.trim();
  if (!question) return;
  const mode = document.getElementById('mode').value;
  const source = document.getElementById('source').value.trim();

  submitBtn.disabled = true;
  statusEl.textContent = 'Thinking... (this can take a while in --full mode)';
  statusEl.classList.remove('error');
  outputEl.textContent = '';

  try {
    const resp = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, mode, source }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      statusEl.textContent = 'Error: ' + (data.detail || resp.statusText);
      statusEl.classList.add('error');
    } else {
      statusEl.textContent = 'Done.';
      outputEl.textContent = data.output;
    }
  } catch (err) {
    statusEl.textContent = 'Error: ' + err;
    statusEl.classList.add('error');
  } finally {
    submitBtn.disabled = false;
  }
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML


@app.post("/api/query")
def query(req: QueryRequest):
    return {"output": _run_query(req)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
