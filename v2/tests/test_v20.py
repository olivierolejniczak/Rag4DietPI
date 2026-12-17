import unittest

from ragathome import harness, manifest, metrics, synthetic
from ragathome.bm25 import MemoryBM25
from ragathome.decision import decide
from ragathome.timing import StageTimer, percentile


class MetricsTest(unittest.TestCase):
    def test_perfect_and_missing(self):
        self.assertEqual(metrics.ndcg_at(["a"], {"a": 1}), 1.0)
        self.assertEqual(metrics.ndcg_at(["b"], {"a": 1}), 0.0)
        self.assertEqual(metrics.mrr(["b", "a"], {"a": 1}), 0.5)

    def test_duplicates_do_not_inflate(self):
        self.assertEqual(metrics.ndcg_at(["a", "a"], {"a": 1}), 1.0)
        self.assertEqual(metrics.recall_at(["a", "a"], {"a": 1, "b": 1}), 0.5)


class TimingTest(unittest.TestCase):
    def test_percentile(self):
        values = list(range(1, 101))
        self.assertEqual((percentile(values, 50), percentile(values, 95)), (50, 95))
        self.assertIsNone(percentile([], 95))

    def test_stage_recorded_on_error(self):
        timer = StageTimer()
        with self.assertRaises(KeyError), timer.stage("x"):
            raise KeyError()
        self.assertEqual(timer.summary()["x"]["count"], 1)


class ManifestTest(unittest.TestCase):
    def test_parsers(self):
        self.assertEqual(manifest.parse_lscpu("Model name:   X\nCPU(s):  6\nNUMA node0 CPU(s): 0-5"),
                         {"model_name": "X", "logical_cpus": "6"})
        self.assertEqual(manifest.parse_os_release('ID=debian\nVERSION_ID="13"')["VERSION_ID"], "13")

    def test_fingerprint(self):
        self.assertEqual(manifest.fingerprint([("a", "1"), ("b", "2")]),
                         manifest.fingerprint([("b", "2"), ("a", "1")]))
        self.assertNotEqual(manifest.fingerprint([("a", "1")]), manifest.fingerprint([("a", "2")]))


class DecisionTest(unittest.TestCase):
    base = {str(i): 0.8 for i in range(50)}

    def test_verdicts(self):
        self.assertEqual(decide(self.base, dict(self.base))["verdict"], "KEEP")
        self.assertEqual(decide(self.base, {q: 0.7 for q in self.base})["verdict"], "REVERT")
        noisy = {q: 0.8 + (0.3 if int(q) % 2 else -0.3) for q in self.base}
        self.assertEqual(decide(self.base, noisy)["verdict"], "INCONCLUSIVE")

    def test_mismatched_queries_rejected(self):
        with self.assertRaises(ValueError):
            decide(self.base, {"other": 1.0})


class HarnessTest(unittest.TestCase):
    def run_smoke(self):
        retriever = MemoryBM25()
        return retriever, harness.run(retriever, synthetic.CORPUS, synthetic.QUERIES, {})

    def test_end_to_end(self):
        retriever, result = self.run_smoke()
        self.assertEqual((result["scored_queries"], result["unscored_queries"]), (6, 1))
        self.assertEqual(result["timings"]["retrieval"]["count"], len(synthetic.QUERIES))
        self.assertEqual(harness.compare(result, result)["verdict"], "KEEP")
        self.assertEqual(harness.lifecycle_check(retriever, synthetic.CORPUS,
                                                 synthetic.DELETED, synthetic.MODIFIED), [])

    def test_lifecycle_detects_ignored_delete(self):
        class Broken(MemoryBM25):
            def delete(self, doc_id):
                pass

        retriever = Broken()
        for item in synthetic.CORPUS.items():
            retriever.upsert(*item)
        self.assertTrue(harness.lifecycle_check(retriever, synthetic.CORPUS, ["notice-v1"], {}))

    def test_relevant_ids_exist(self):
        for query in synthetic.QUERIES:
            self.assertLessEqual(set(query["relevant"]), set(synthetic.CORPUS))


class DatasetsTest(unittest.TestCase):
    def test_split_is_deterministic_and_balanced(self):
        from ragathome import datasets
        ids = [f"q{i}" for i in range(3000)]
        splits = [datasets.split_of(q) for q in ids]
        self.assertEqual(splits, [datasets.split_of(q) for q in ids])
        for name, share in datasets.SPLITS:
            self.assertAlmostEqual(splits.count(name) / len(ids), share / 100, delta=0.03)

    def test_final_test_needs_approval(self):
        from ragathome import datasets
        with self.assertRaises(PermissionError):
            datasets.load("multihop-rag", "test")

    def test_frozen_split_detects_change(self):
        import json, os, tempfile
        from unittest import mock
        from ragathome import datasets
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "datasets", "toy")
            os.makedirs(d)
            q = {"id": "q", "text": "t", "relevant": {"a": 1}, "split": "validation"}
            for fname, rows in (("docs.jsonl", [{"id": "a", "title": "", "text": "x"}]), ("queries.jsonl", [q])):
                datasets._write_jsonl(os.path.join(d, fname), rows)
            open(os.path.join(d, "meta.json"), "w").write("{}")
            with mock.patch.object(datasets, "DATA_DIR", tmp), \
                    mock.patch.object(datasets, "FROZEN", os.path.join(tmp, "frozen.json")):
                datasets.freeze(["toy"])
                self.assertEqual(len(datasets.load("toy", "validation")[1]), 1)
                with self.assertRaises(ValueError):
                    datasets.freeze(["toy"])
                datasets._write_jsonl(os.path.join(d, "queries.jsonl"), [q | {"relevant": {"a": 2}}])
                with self.assertRaises(ValueError):
                    datasets.load("toy", "validation")

    def test_passages_map_to_documents(self):
        from ragathome import datasets
        corpus = {"d1::0": "alpha beta", "d1::1": "alpha gamma", "d2::0": "delta"}
        queries = [{"id": "q", "text": "alpha", "relevant": {"d1": 1}}]
        result = harness.run(MemoryBM25(), corpus, queries, {}, doc_of=datasets.doc_of)
        self.assertEqual(result["queries"][0]["ranked"], ["d1"])
        self.assertEqual(datasets.doc_of("123#4::7"), "123#4")


class ResourcesTest(unittest.TestCase):
    def test_rss_includes_children(self):
        import os, subprocess
        from ragathome.resources import _rss_kib
        alone = _rss_kib(os.getpid())
        child = subprocess.Popen(["sleep", "5"])
        try:
            import time; time.sleep(0.2)
            self.assertGreater(_rss_kib(os.getpid()), alone)
        finally:
            child.kill(); child.wait()


class BaselineGuardTest(unittest.TestCase):
    def test_rejects_unprefixed_collection(self):
        from ragathome.baseline import QdrantBaseline
        with self.assertRaises(ValueError):
            QdrantBaseline("documents")

    def test_resume_hash_check(self):
        import hashlib
        from ragathome.baseline import check_reuse, point_id
        corpus = {"a": "alpha", "b": "beta", "c": "gamma"}
        have = {point_id("a"), point_id("b")}
        stored = {point_id("a"): hashlib.sha256(b"alpha").hexdigest(),
                  point_id("b"): hashlib.sha256(b"old beta").hexdigest()}
        pending, mismatched = check_reuse(corpus, have, stored)
        self.assertEqual(pending, ["c"])
        self.assertEqual(mismatched, ["b"])

    def test_existing_ids_missing_collection_vs_error(self):
        from unittest import mock
        from ragathome.baseline import QdrantBaseline
        obj = object.__new__(QdrantBaseline)
        obj.collection = "rah_test"

        class Missing:
            def scroll(self, *a, **k):
                raise ValueError("Collection `rah_test` doesn't exist!")

        with mock.patch.object(obj, "_client", return_value=Missing()):
            self.assertEqual(obj.existing_ids(), set())

        class Broken:
            def scroll(self, *a, **k):
                raise TimeoutError("timeout")

            def get_collection(self, *a, **k):
                return object()

        with mock.patch.object(obj, "_client", return_value=Broken()):
            with self.assertRaises(RuntimeError):
                obj.existing_ids()


if __name__ == "__main__":
    unittest.main()


class AuditScoreTest(unittest.TestCase):
    def test_rate_and_gate(self):
        from ragathome import audit_score
        self.assertEqual(audit_score.wilson(0, 0), None)
        lo, hi = audit_score.wilson(19, 20)
        self.assertTrue(lo < 0.95 < hi)
