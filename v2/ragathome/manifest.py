"""Run manifest: system, code and corpus identity. Never collects serial numbers."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time


def _run(cmd):
    """Command output, or None when unavailable (recorded as unknown, never guessed)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True,
                             env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def parse_lscpu(text):
    wanted = {"Model name": "model_name", "CPU(s)": "logical_cpus",
              "Core(s) per socket": "cores_per_socket", "Socket(s)": "sockets",
              "Thread(s) per core": "threads_per_core"}
    found = {}
    for line in (text or "").splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in wanted:
            found[wanted[key.strip()]] = value.strip()
    return found


def parse_os_release(text):
    pairs = dict(l.split("=", 1) for l in (text or "").splitlines() if "=" in l)
    return {k: pairs.get(k, "").strip('"') or None for k in ("ID", "VERSION_ID", "PRETTY_NAME")}


def system_info(data_dir="."):
    try:
        with open("/etc/os-release", encoding="utf-8") as f:
            os_release = f.read()
    except OSError:
        os_release = ""
    mem_kib = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            mem_kib = next(int(l.split()[1]) for l in f if l.startswith("MemTotal:"))
    except (OSError, StopIteration):
        pass
    disk = shutil.disk_usage(data_dir)
    return {
        "cpu": parse_lscpu(_run(["lscpu"])),
        "ram_total_kib": mem_kib,
        "block_devices": _run(["lsblk", "-d", "-o", "NAME,SIZE,ROTA,TYPE"]),
        "data_disk": {"total_bytes": disk.total, "free_bytes": disk.free},
        "os": parse_os_release(os_release),
        "gpu_detected": shutil.which("nvidia-smi") is not None,
        "python": platform.python_version(),
    }


def git_info(repo_dir):
    commit = _run(["git", "-C", repo_dir, "rev-parse", "HEAD"])
    status = _run(["git", "-C", repo_dir, "status", "--porcelain"])
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def fingerprint(items):
    """Order-independent SHA-256 of (id, text) pairs."""
    digest = hashlib.sha256()
    for doc_id, text in sorted(items):
        digest.update(json.dumps([doc_id, text], ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def build_manifest(corpus, config, repo_dir="."):
    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "system": system_info(repo_dir),
        "code": git_info(repo_dir),
        "corpus": {"documents": len(corpus), "sha256": fingerprint(corpus.items())},
        "config": config,
    }
