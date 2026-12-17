"""File-level lifecycle test (CDC 4.4) against a throwaway V2 Qdrant collection.

Runs production lib/ingest_main on a small synthetic file set: identical copy,
near-duplicate, rename across folders, modification, delete one duplicate path,
delete the last path, and version/provenance fields. Writes JSON and exits 1 on
any failed check.

python3 -m ragathome.lifecycle --out results/lifecycle.json
"""
import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
import tempfile

import requests

from . import baseline


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _scroll(host, collection):
    url = f"{host}/collections/{collection}/points/scroll"
    points, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": True, "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        resp = requests.post(url, json=body, timeout=30)
        if resp.status_code != 200:
            return []
        result = resp.json().get("result", {})
        points.extend(result.get("points", []))
        offset = result.get("next_page_offset")
        if not offset:
            return points


def _delete_collection(host, collection):
    try:
        requests.delete(f"{host}/collections/{collection}", timeout=30)
    except Exception:
        pass


def _check(checks, name, ok, detail=""):
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def run(qdrant_host=None, collection=None, keep=False):
    if qdrant_host is None:
        qdrant_host = os.environ.get("QDRANT_HOST_V2", "http://127.0.0.1:6433")
    if not collection:
        collection = "rah_lifecycle_" + secrets.token_hex(3)
    if not collection.startswith("rah_"):
        raise ValueError("lifecycle collection must be prefixed rah_")
    host = qdrant_host.rstrip("/")
    base = collection
    archive_collection = f"{base}__archives"

    cache_dir = baseline.DEFAULT_CACHE
    if not os.path.isdir(cache_dir):
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", cache_dir)

    root = tempfile.mkdtemp(prefix="rah_lifecycle_")
    docs = os.path.join(root, "documents")
    os.makedirs(os.path.join(docs, "copies"))
    cache_root = os.path.join(root, "cache")
    queries = os.path.join(cache_root, "queries")
    os.makedirs(queries)

    env = dict(baseline.BASELINE_ENV)
    env.update({
        "QDRANT_HOST": host,
        "COLLECTION_NAME": base,
        "FASTEMBED_CACHE_DIR": cache_dir,
        "EMBEDDING_DIMENSION": "768",
        "DOCUMENTS_DIR": docs,
        "INGEST_TRACKING_DIR": os.path.join(root, "tracking"),
        "DOC_DEDUP_INDEX": os.path.join(root, "dedup.json"),
        "DOC_DEDUP_ENABLED": "true",
        "CACHE_DIR": cache_root,
        "CHUNK_SIZE": "500",
        "CHUNK_OVERLAP": "80",
        "PARENT_CHUNKING_ENABLED": "false",
    })
    os.environ.update(env)
    if baseline.LIB_DIR not in sys.path:
        sys.path.insert(0, baseline.LIB_DIR)
    import ingest_main

    checks = []

    def write(rel, text):
        path = os.path.join(docs, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def ingest():
        return ingest_main.ingest_directory(docs, host, base, chunk_size=500,
                                            chunk_overlap=80, collection_root=docs)

    try:
        notice = "# Notice\n\nFictional Pellow kettle notice. Descale every 30 uses.\n"
        near = "# Notice\n\nFictional Pellow kettle notice. Descale every 30 uses. Printed 2029.\n"
        write("notice-a.txt", notice)
        shutil.copyfile(os.path.join(docs, "notice-a.txt"),
                        os.path.join(docs, "copies", "notice-a-copy.txt"))
        write("notice-a-near.txt", near)
        write("rapport.txt", "# Rapport\n\nLe seuil d'alerte du capteur est fixe a 42 degres.\n")
        write("maj.txt", "# Delai\n\nLe delai de traitement est de 10 jours.\n")

        res1 = ingest()
        pts = _scroll(host, base)
        by_fp = {}
        for p in pts:
            by_fp.setdefault(p["payload"].get("filepath"), []).append(p)

        notice_pts = by_fp.get(os.path.join(docs, "notice-a.txt"), [])
        notice_paths = sorted(notice_pts[0]["payload"].get("paths", [])) if notice_pts else []
        _check(checks, "duplicate_indexed_once_all_paths_kept",
               bool(notice_pts) and notice_paths == sorted([
                   os.path.join(docs, "notice-a.txt"),
                   os.path.join(docs, "copies", "notice-a-copy.txt")]),
               f"paths={notice_paths}")

        flagged = {r["filename"]: r.get("near_duplicate_of")
                   for r in res1["files"] if r.get("near_duplicate_of")}
        _check(checks, "near_duplicate_flagged_not_removed",
               bool(flagged) and set(flagged) <= {"notice-a.txt", "notice-a-near.txt"}
               and bool(by_fp.get(os.path.join(docs, "notice-a-near.txt"))),
               f"flags={flagged}")

        payload = notice_pts[0]["payload"] if notice_pts else {}
        _check(checks, "versions_and_provenance_fields",
               all(payload.get(k) for k in ("content_hash", "parser_version",
                                            "chunker_version", "embedding_model"))
               and payload.get("chunk_index") == 0 and payload.get("section_path") == "Notice",
               f"fields={ {k: payload.get(k) for k in ('content_hash', 'parser_version', 'chunker_version', 'embedding_model', 'section_path')} }")

        rapport_pts = by_fp.get(os.path.join(docs, "rapport.txt"), [])
        old_ids = sorted(p["id"] for p in rapport_pts)
        old_hash = rapport_pts[0]["payload"].get("content_hash") if rapport_pts else None
        _check(checks, "initial_documents_indexed", bool(rapport_pts) and bool(old_ids),
               f"indexed={sorted(k for k in by_fp if k)}")

        # Rename across top-level folders (base -> base__archives)
        os.makedirs(os.path.join(docs, "archives"), exist_ok=True)
        shutil.move(os.path.join(docs, "rapport.txt"), os.path.join(docs, "archives", "rapport.txt"))
        ingest()
        base_pts = _scroll(host, base)
        arch_pts = _scroll(host, archive_collection)
        new_fp = os.path.join(docs, "archives", "rapport.txt")
        arch_rapport = [p for p in arch_pts if p["payload"].get("filepath") == new_fp]
        _check(checks, "rename_updates_path_without_reembedding",
               bool(arch_rapport)
               and sorted(p["id"] for p in arch_rapport) == old_ids
               and arch_rapport[0]["payload"].get("content_hash") == old_hash
               and arch_rapport[0]["payload"].get("paths") == [new_fp]
               and not any(p["payload"].get("filepath") == os.path.join(docs, "rapport.txt")
                           for p in base_pts),
               f"ids_same={sorted(p['id'] for p in arch_rapport) == old_ids}")

        # Modification: same path, new text -> old passages gone
        maj_path = os.path.join(docs, "maj.txt")
        maj_old = by_fp.get(maj_path, [])
        old_maj_hash = maj_old[0]["payload"].get("content_hash") if maj_old else None
        write("maj.txt", "# Delai\n\nLe delai de traitement est de 30 jours.\n")
        ingest()
        all_now = _scroll(host, base) + _scroll(host, archive_collection)
        maj_now = [p for p in all_now if p["payload"].get("filepath") == maj_path]
        old_text_left = any("10 jours" in (p["payload"].get("text") or "") for p in all_now)
        _check(checks, "modification_replaces_old_passages",
               bool(maj_now)
               and any("30 jours" in (p["payload"].get("text") or "") for p in maj_now)
               and all(p["payload"].get("content_hash") != old_maj_hash for p in maj_now)
               and not old_text_left,
               f"new_hash={maj_now[0]['payload'].get('content_hash') if maj_now else None} old_hash={old_maj_hash}")

        # Delete one duplicate path only
        os.remove(os.path.join(docs, "copies", "notice-a-copy.txt"))
        ingest()
        notice_now = [p for p in _scroll(host, base)
                      if p["payload"].get("content_hash") == notice_pts[0]["payload"].get("content_hash")]
        _check(checks, "delete_one_duplicate_path_keeps_original",
               bool(notice_now)
               and notice_now[0]["payload"].get("paths") == [os.path.join(docs, "notice-a.txt")],
               f"paths={notice_now[0]['payload'].get('paths') if notice_now else None}")

        # Delete last path -> points, tracking and query cache removed
        with open(os.path.join(queries, "probe.json"), "w", encoding="utf-8") as f:
            f.write("{}")
        os.remove(os.path.join(docs, "notice-a.txt"))
        res_last = ingest()
        notice_hash = notice_pts[0]["payload"].get("content_hash")
        remaining = [p for p in _scroll(host, base)
                     if p["payload"].get("content_hash") == notice_hash]
        track_left = []
        track_dir = env["INGEST_TRACKING_DIR"]
        if os.path.isdir(track_dir):
            for name in os.listdir(track_dir):
                if not name.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(track_dir, name), encoding="utf-8") as f:
                        if json.load(f).get("points_hash") == notice_hash:
                            track_left.append(name)
                except Exception:
                    pass
        cache_clear = os.path.isdir(queries) and not os.listdir(queries)
        _check(checks, "delete_last_path_removes_points_tracking_cache",
               not remaining and not track_left and cache_clear,
               f"remaining={len(remaining)} track_left={len(track_left)} cache_clear={cache_clear} lifecycle={res_last.get('lifecycle')}")

        return {
            "collection": base,
            "checks": checks,
            "problems": [c["name"] for c in checks if not c["ok"]],
            "ok": all(c["ok"] for c in checks),
        }
    finally:
        if not keep:
            _delete_collection(host, base)
            _delete_collection(host, archive_collection)
        shutil.rmtree(root, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--qdrant-host", default=None)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--keep", action="store_true", help="keep the probe collection")
    args = parser.parse_args(argv)
    result = run(args.qdrant_host, args.collection, args.keep)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({"ok": result["ok"], "problems": result["problems"],
                      "checks": len(result["checks"])}))
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
