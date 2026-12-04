"""LAN-reachable HTTP API for triggering ./ingest.sh remotely.

Test-lab component: intentionally unauthenticated, no TLS, no rate limiting
(see README "Remote ingestion (LAN API)"). Only run this on a trusted LAN.

Every job shells out to the real ./ingest.sh (subprocess), so this module
NEVER reimplements ingestion logic - the CLI and the API always behave
identically. Jobs are tracked in-memory only: a service restart loses job
history, which is acceptable for a lab tool.
"""
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)


def _load_env_value(key: str, default: str) -> str:
    """Read KEY=value from config.env, same default ingest.sh falls back to."""
    config_path = PROJECT_DIR / "config.env"
    if config_path.exists():
        for line in config_path.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1].strip()
    return default


DOCUMENTS_DIR = Path(_load_env_value("DOCUMENTS_DIR", "./documents")).expanduser().resolve()
API_PORT = int(_load_env_value("INGEST_API_PORT", "8090"))
UPLOAD_STAGING_DIR = DOCUMENTS_DIR / "_api_uploads"

app = FastAPI(title="Rag4DietPI Ingest API")

_jobs_lock = threading.Lock()
_jobs = {}  # job_id -> {"proc": Popen, "cmd": [...], "log_path": str, "started_at": float}
_JOB_HISTORY_LIMIT = 200


class IngestRequest(BaseModel):
    path: Optional[str] = None
    url: Optional[str] = None
    force: bool = False
    recreate: bool = False


def _resolve_target_path(subpath: str) -> Path:
    """Resolve `subpath` under DOCUMENTS_DIR, rejecting anything that escapes it."""
    if os.path.isabs(subpath):
        raise HTTPException(status_code=400, detail="path must be relative to the documents directory")
    candidate = (DOCUMENTS_DIR / subpath).resolve()
    try:
        candidate.relative_to(DOCUMENTS_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"path escapes the documents directory: {subpath}")
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"path not found: {candidate}")
    return candidate


def _start_job(args: list) -> str:
    job_id = uuid.uuid4().hex[:12]
    log_path = LOG_DIR / f"ingest-{job_id}.log"
    cmd = [str(PROJECT_DIR / "ingest.sh")] + args
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_DIR),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            shell=False,
        )
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "cmd": cmd,
            "proc": proc,
            "log_path": str(log_path),
            "started_at": time.time(),
        }
        # Cap in-memory history so a long-lived service can't grow unbounded.
        if len(_jobs) > _JOB_HISTORY_LIMIT:
            oldest = min(_jobs, key=lambda k: _jobs[k]["started_at"])
            _jobs.pop(oldest, None)
    return job_id


def _job_status(job: dict) -> str:
    returncode = job["proc"].poll()
    if returncode is None:
        return "running"
    return "done" if returncode == 0 else "failed"


@app.get("/")
def health():
    return {"status": "ok", "documents_dir": str(DOCUMENTS_DIR)}


@app.post("/ingest")
def ingest(req: IngestRequest):
    if bool(req.path) == bool(req.url):
        raise HTTPException(status_code=400, detail="provide exactly one of 'path' or 'url'")
    args = []
    if req.force:
        args.append("--force")
    if req.recreate:
        args.append("--recreate")
    if req.url:
        args += ["--url", req.url]
    else:
        args.append(str(_resolve_target_path(req.path)))
    job_id = _start_job(args)
    return {"job_id": job_id, "status": "queued"}


@app.post("/ingest/upload")
async def ingest_upload(files: list[UploadFile] = File(...), force: bool = False, recreate: bool = False):
    if not files:
        raise HTTPException(status_code=400, detail="no files uploaded")
    job_id = uuid.uuid4().hex[:12]
    staging_dir = UPLOAD_STAGING_DIR / job_id
    staging_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = staging_dir / Path(f.filename).name  # strip any path components
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
    args = []
    if force:
        args.append("--force")
    if recreate:
        args.append("--recreate")
    args.append(str(staging_dir))
    real_job_id = _start_job(args)
    return {"job_id": real_job_id, "status": "queued", "staged_files": [f.filename for f in files]}


@app.get("/status/{job_id}")
def status(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    log_tail = ""
    log_path = Path(job["log_path"])
    if log_path.exists():
        log_tail = log_path.read_bytes()[-8000:].decode("utf-8", errors="replace")
    return {
        "job_id": job_id,
        "status": _job_status(job),
        "started_at": job["started_at"],
        "cmd": job["cmd"],
        "log_tail": log_tail,
    }


@app.get("/jobs")
def jobs():
    with _jobs_lock:
        items = sorted(_jobs.values(), key=lambda j: j["started_at"], reverse=True)
        return [
            {"job_id": j["job_id"], "status": _job_status(j), "started_at": j["started_at"], "cmd": j["cmd"]}
            for j in items
        ]


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=API_PORT)
