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


class BaselineGuardTest(unittest.TestCase):
    def test_rejects_unprefixed_collection(self):
        from ragathome.baseline import QdrantBaseline
        with self.assertRaises(ValueError):
            QdrantBaseline("documents")


if __name__ == "__main__":
    unittest.main()
