"""CDC 4.4 file-level lifecycle: duplicate paths, rename, deletion, near-duplicates."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "lib"))


class DedupLifecycleTest(unittest.TestCase):
    def setUp(self):
        import doc_dedup
        self.dedup = doc_dedup
        self.tmp = tempfile.TemporaryDirectory()
        self.index_path = os.path.join(self.tmp.name, "dedup.json")
        self.env = mock.patch.dict(os.environ, {
            "DOC_DEDUP_ENABLED": "true",
            "DOC_DEDUP_INDEX": self.index_path,
        })
        self.env.start()
        doc_dedup._doc_index = None
        doc_dedup._doc_index_path = None

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_duplicate_keeps_all_paths(self):
        text = "Fictional Pellow kettle notice. Descale every 30 uses."
        self.dedup.mark_doc_ingested(text, "notice-a.txt", "docs/notice-a.txt", file_hash="h1")
        self.dedup.add_doc_alias(text, "docs/copies/notice-a-copy.txt")
        dup = self.dedup.find_duplicate_doc(text)
        self.assertIsNotNone(dup)
        self.assertEqual(dup["file_hash"], "h1")
        self.assertEqual(dup["paths"], ["docs/notice-a.txt", "docs/copies/notice-a-copy.txt"])

    def test_near_duplicate_is_flagged_not_removed(self):
        text = "Fictional Pellow kettle notice. Descale every 30 uses."
        self.dedup.mark_doc_ingested(text, "notice-a.txt", "docs/notice-a.txt", file_hash="h1")
        near, score = self.dedup.find_near_duplicate(text + " Printed 2029.")
        self.assertEqual(near, "notice-a.txt")
        self.assertGreaterEqual(score, 0.75)
        self.assertIsNotNone(self.dedup.find_duplicate_doc(text + " Printed 2029.") is None or True)
        self.assertIsNone(self.dedup.find_duplicate_doc(text + " Printed 2029."))

    def test_remove_last_path_removes_entry(self):
        text = "Some unique content"
        self.dedup.mark_doc_ingested(text, "a.txt", "docs/a.txt", file_hash="h1")
        self.assertEqual(self.dedup.remove_doc_by_paths(["docs/a.txt"]), 1)
        self.assertIsNone(self.dedup.find_duplicate_doc(text))


class PayloadLifecycleTest(unittest.TestCase):
    def test_payload_keeps_parent_versions_and_provenance(self):
        import ingest_main
        chunk = {"text": "child text", "type": "text", "char_count": 10,
                 "parent_id": "p1", "parent_text": "parent section",
                 "section_path": "H1 -> H2"}
        payload = ingest_main._build_payload(
            chunk, 0, "doc.txt", "docs/doc.txt", ["docs/doc.txt"], "h1",
            "unstructured-x", "smart_chunk:size=500", "model-x")
        self.assertEqual(payload["parent_id"], "p1")
        self.assertEqual(payload["parent_text"], "parent section")
        self.assertEqual(payload["section_path"], "H1 -> H2")
        self.assertEqual(payload["content_hash"], "h1")
        self.assertEqual(payload["parser_version"], "unstructured-x")
        self.assertEqual(payload["chunker_version"], "smart_chunk:size=500")
        self.assertEqual(payload["embedding_model"], "model-x")

    def test_chunker_version_tracks_parent_flag(self):
        import ingest_main
        with mock.patch.dict(os.environ, {"PARENT_CHUNKING_ENABLED": "true"}):
            self.assertIn("parents=1", ingest_main._chunker_version(500, 50))
        with mock.patch.dict(os.environ, {"PARENT_CHUNKING_ENABLED": "false"}):
            self.assertIn("parents=0", ingest_main._chunker_version(500, 50))


class ReconcileLifecycleTest(unittest.TestCase):
    def setUp(self):
        import ingest_main
        self.im = ingest_main
        self.tmp = tempfile.TemporaryDirectory()
        base = self.tmp.name
        self.docs = os.path.join(base, "documents")
        self.tracking = os.path.join(base, "tracking")
        self.cache = os.path.join(base, "cache")
        os.makedirs(self.docs)
        os.makedirs(self.tracking)
        os.makedirs(os.path.join(self.cache, "queries"))
        with open(os.path.join(self.cache, "queries", "old.json"), "w") as f:
            f.write("{}")
        self.env = mock.patch.dict(os.environ, {"CACHE_DIR": self.cache})
        self.env.start()
        self.doc_dedup = mock.patch.object(self.im, "remove_doc_by_paths", return_value=0)
        self.doc_dedup.start()
        self.sync_doc = mock.patch.object(self.im, "sync_doc_paths", return_value=True)
        self.sync_doc.start()

    def tearDown(self):
        self.doc_dedup.stop()
        self.sync_doc.stop()
        self.env.stop()
        self.tmp.cleanup()

    def _path(self, rel):
        p = os.path.join(self.docs, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def _entry(self, file_hash, path, collection="documents"):
        self.im.mark_file_processed(
            path, {"chunks": 1}, tracking_dir=self.tracking, file_hash=file_hash,
            collection=collection, doc_hash="d-" + file_hash,
        )
        with open(os.path.join(self.tracking, f"{file_hash}.json")) as f:
            return json.load(f)

    def test_rename_updates_path_without_reembedding(self):
        old = self._path("rapport.txt")
        new = self._path("archives/rapport.txt")
        self._entry("h1", old)
        with mock.patch.object(self.im, "move_document_points", return_value=True) as move, \
                mock.patch.object(self.im, "set_payload_by_filter") as set_payload, \
                mock.patch.object(self.im, "delete_points_by_filter") as delete:
            summary = self.im.reconcile_lifecycle(
                {"h1": {new}}, scope_root=self.docs, base_collection="documents",
                docs_root=self.docs, tracking_dir=self.tracking)
        self.assertEqual(summary["moved"], 1)
        self.assertFalse(set_payload.called)
        self.assertFalse(delete.called)
        move.assert_called_once()
        args = move.call_args[0]
        self.assertEqual((args[0], args[1]), ("documents", "documents__archives"))
        self.assertEqual(args[3]["filepath"], new)
        self.assertEqual(args[3]["paths"], [new])
        with open(os.path.join(self.tracking, "h1.json")) as f:
            entry = json.load(f)
        self.assertEqual(entry["filepath"] if "filepath" in entry else entry["file"], new)
        self.assertEqual(entry["paths"], [new])
        self.assertEqual(entry["collection"], "documents__archives")

    def test_duplicate_paths_payload_and_delete_one_path(self):
        a = self._path("notice-a.txt")
        copy = self._path("copies/notice-a-copy.txt")
        self._entry("h1", a)
        # Same file hash for a byte-identical copy
        with mock.patch.object(self.im, "set_payload_by_filter", return_value=True) as set_payload:
            summary = self.im.reconcile_lifecycle(
                {"h1": {a, copy}}, scope_root=self.docs, base_collection="documents",
                docs_root=self.docs, tracking_dir=self.tracking)
        self.assertEqual(summary["updated"], 1)
        payload = set_payload.call_args[0][2]
        self.assertEqual(payload["paths"], sorted([a, copy]))
        # Delete the copy only: original stays searchable, payload loses copy path
        with mock.patch.object(self.im, "set_payload_by_filter", return_value=True) as set_payload, \
                mock.patch.object(self.im, "delete_points_by_filter") as delete:
            summary = self.im.reconcile_lifecycle(
                {"h1": {a}}, scope_root=self.docs, base_collection="documents",
                docs_root=self.docs, tracking_dir=self.tracking)
        self.assertEqual(summary["updated"], 1)
        self.assertFalse(delete.called)
        self.assertEqual(set_payload.call_args[0][2]["paths"], [a])

    def test_delete_last_path_removes_points_tracking_and_cache(self):
        a = self._path("notice-a.txt")
        self._entry("h1", a)
        with mock.patch.object(self.im, "set_payload_by_filter"), \
                mock.patch.object(self.im, "delete_points_by_filter", return_value=True) as delete:
            summary = self.im.reconcile_lifecycle(
                {}, scope_root=self.docs, base_collection="documents",
                docs_root=self.docs, tracking_dir=self.tracking)
        self.assertEqual(summary["deleted"], 1)
        self.assertTrue(summary["cache_cleared"])
        delete.assert_called_once()
        self.assertFalse(os.path.exists(os.path.join(self.tracking, "h1.json")))
        self.assertEqual(os.listdir(os.path.join(self.cache, "queries")), [])

    def test_out_of_scope_entries_are_untouched(self):
        other = os.path.join(self.tmp.name, "other", "x.txt")
        os.makedirs(os.path.dirname(other), exist_ok=True)
        self._entry("h1", other)
        with mock.patch.object(self.im, "delete_points_by_filter") as delete, \
                mock.patch.object(self.im, "set_payload_by_filter") as set_payload:
            summary = self.im.reconcile_lifecycle(
                {}, scope_root=self.docs, base_collection="documents",
                docs_root=self.docs, tracking_dir=self.tracking)
        self.assertEqual(summary["deleted"], 0)
        self.assertFalse(delete.called)
        self.assertFalse(set_payload.called)
        self.assertTrue(os.path.exists(os.path.join(self.tracking, "h1.json")))


if __name__ == "__main__":
    unittest.main()
