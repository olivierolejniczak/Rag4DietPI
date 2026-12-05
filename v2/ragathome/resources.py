"""Resource tracking during a run (RAM, swap, RSS of this process and of Qdrant, disk) and the load sheet."""
import os
import resource
import shutil
import subprocess
import threading

from .timing import percentile

DATA_DIR = os.environ.get("RAH_DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "rag-at-home-data"))


def _meminfo():
    with open("/proc/meminfo", encoding="utf-8") as f:
        return {l.split(":")[0]: int(l.split()[1]) for l in f}


def _rss_kib(pid):
    """RSS of pid and its descendants (a container's pid is often an entrypoint shell)."""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            rss = next(int(l.split()[1]) for l in f if l.startswith("VmRSS:"))
        with open(f"/proc/{pid}/task/{pid}/children", encoding="utf-8") as f:
            children = f.read().split()
    except (OSError, StopIteration):
        return None
    return rss + sum(_rss_kib(int(c)) or 0 for c in children)


def _du_bytes(path):
    try:
        out = subprocess.run(["du", "-sb", path], capture_output=True, text=True, timeout=120, check=True)
        return int(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def container_pid(name):
    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{.State.Pid}}", name],
                             capture_output=True, text=True, timeout=10, check=True)
        return int(out.stdout.strip()) or None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class ResourceMonitor:
    """Samples every `interval` seconds in a thread. Peaks are sampled, so short spikes can be missed."""

    def __init__(self, data_dir, qdrant_pid=None, interval=1.0):
        self.data_dir, self.qdrant_pid, self.interval = data_dir, qdrant_pid, interval
        self.min_available = self.max_swap = self.max_qdrant_rss = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        m = _meminfo()
        swap = m["SwapTotal"] - m["SwapFree"]
        self.min_available = m["MemAvailable"] if self.min_available is None else min(self.min_available, m["MemAvailable"])
        self.max_swap = swap if self.max_swap is None else max(self.max_swap, swap)
        rss = _rss_kib(self.qdrant_pid) if self.qdrant_pid else None
        if rss is not None:
            self.max_qdrant_rss = max(self.max_qdrant_rss or 0, rss)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        m = _meminfo()
        self.start = {"swap_used_kib": m["SwapTotal"] - m["SwapFree"], "mem_available_kib": m["MemAvailable"],
                      "disk_free_bytes": shutil.disk_usage(self.data_dir).free, "data_dir_bytes": _du_bytes(self.data_dir)}
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()
        m = _meminfo()
        self.summary = {
            "start": self.start,
            "mem_total_kib": m["MemTotal"],
            "min_mem_available_kib": self.min_available,
            "max_swap_used_kib": self.max_swap,
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_qdrant_rss_kib": self.max_qdrant_rss,
            "end_disk_free_bytes": shutil.disk_usage(self.data_dir).free,
            "end_data_dir_bytes": _du_bytes(self.data_dir),
            "sampling_interval_s": self.interval,
        }
        return False


def load_sheet(dataset, docs, chunks, languages):
    """Load sheet (CDC section 1) for a public text dataset. Fields that do not apply say so."""
    sizes = [len(d["text"].encode("utf-8")) for d in docs]
    per_doc = {}
    for chunk_id in chunks:
        doc = chunk_id.rsplit("::", 1)[0]
        per_doc[doc] = per_doc.get(doc, 0) + 1
    counts = list(per_doc.values()) or [0]
    return {
        "dataset": dataset,
        "formats": {"plain text (jsonl)": len(docs)},
        "document_bytes": {"median": percentile(sizes, 50), "p95": percentile(sizes, 95), "max": max(sizes, default=0)},
        "pages": "n/a (no paginated sources)",
        "languages": languages,
        "scanned_pdf_ocr_share": 0.0,
        "tables_with_useful_information": "not measured (text-only public dataset)",
        "passages": {"total": len(chunks), "mean_per_document": len(chunks) / len(docs) if docs else 0,
                     "p95_per_document": percentile(counts, 95)},
        "updates": "none during the run (static benchmark)",
        "users": "one active user, one interactive query at a time",
        "background_load": "none (measured idle unless stated)",
    }
