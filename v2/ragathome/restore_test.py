"""V2.5-b: timed config rollback (int8 on/off) and snapshot -> copy off NVMe -> restore under a new name."""
import json
import os
import sys
import time
import urllib.request

from qdrant_client import QdrantClient, models

HOST = "http://127.0.0.1:6433"
SRC = "rah_miracl_en_17921_dense_multilingual_e5_large"
SMOKE = "rah_smoke_dense_multilingual_e5_large"
COPY = "rah_restoretest_copy"
DEST = "/mnt/usb2/rah-restore-test"
client = QdrantClient(url=HOST, timeout=3600)


def probe(name, n=20):
    pts, _ = client.scroll(name, limit=n, with_vectors=["dense"])
    return {str(p.id): [str(r.id) for r in client.query_points(name, query=p.vector["dense"], using="dense", limit=10).points]
            for p in pts}


def timed(fn):
    t = time.time()
    out = fn()
    return out, round(time.time() - t, 2)


def rollback():
    before = probe(SMOKE, 6)
    _, on = timed(lambda: client.update_collection(SMOKE, quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True))))
    mid = probe(SMOKE, 6)
    _, off = timed(lambda: client.update_collection(SMOKE, quantization_config=models.Disabled.DISABLED))
    after = probe(SMOKE, 6)
    return {"int8_on_s": on, "int8_off_s": off, "same_after_off": before == after, "same_with_int8": before == mid}


def backup_restore():
    req = lambda path, method="GET", data=None, headers={}: urllib.request.urlopen(
        urllib.request.Request(HOST + path, data=data, method=method, headers=headers), timeout=3600)
    r = {}
    snap, r["snapshot_s"] = timed(lambda: json.load(req(f"/collections/{SRC}/snapshots", "POST"))["result"]["name"])
    os.makedirs(DEST, exist_ok=True)
    path = f"{DEST}/{snap}"

    def download():
        with req(f"/collections/{SRC}/snapshots/{snap}") as src, open(path, "wb") as f:
            while chunk := src.read(1 << 20):
                f.write(chunk)
    _, r["copy_s"] = timed(download)
    r["snapshot_mib"] = round(os.path.getsize(path) / 2**20, 1)
    boundary = "rahbound"
    def upload():
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="snapshot"; filename="{snap}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode() + open(path, "rb").read() + f"\r\n--{boundary}--\r\n".encode()
        return req(f"/collections/{COPY}/snapshots/upload?priority=snapshot", "POST", body,
                   {"Content-Type": f"multipart/form-data; boundary={boundary}"}).read()
    _, r["restore_s"] = timed(upload)
    r["points_src"], r["points_copy"] = client.count(SRC).count, client.count(COPY).count
    a, b = probe(SRC), probe(COPY)
    r["queries_same"] = sum(a[k] == b.get(k) for k in a)
    r["queries"] = len(a)
    r["pass"] = r["points_src"] == r["points_copy"] and r["queries_same"] == r["queries"]
    r["snapshot_name"] = snap
    return r


if __name__ == "__main__":
    if client.collection_exists(COPY):
        sys.exit(f"{COPY} already exists - remove it first (with approval)")
    out = {"rollback": rollback(), "backup_restore": backup_restore()}
    os.makedirs("results/restore", exist_ok=True)
    json.dump(out, open("results/restore/v25b.json", "w"), indent=2)
    print(json.dumps(out, indent=1))
