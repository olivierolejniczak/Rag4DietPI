"""V2 opt-in flags in lib/: default off = unchanged behaviour; lib/ equals its setup-script block."""
import os, sys, unittest
from unittest import mock
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "lib"))

class Flags(unittest.TestCase):
    def test_prefix_and_dim(self):
        import embedding_helper as e
        seen = []
        class M:
            def embed(self, t, **k):
                seen.append(list(t)); import numpy as np; return [np.zeros(2) for _ in t]
        e._model, e._model_name = M(), "x"
        with mock.patch.dict(os.environ, {"RAH_QUERY_PREFIX": "", "RAH_PASSAGE_PREFIX": ""}):
            e.get_embedding("a", "x"); e.get_embeddings_batch(["b"], "x")
        self.assertEqual(seen, [["a"], ["b"]])
        seen.clear()
        with mock.patch.dict(os.environ, {"RAH_QUERY_PREFIX": "query: ", "RAH_PASSAGE_PREFIX": "passage: "}):
            e.get_embedding("a", "x"); e.get_embedding("query: a", "x"); e.get_embeddings_batch(["b"], "x")
        self.assertEqual(seen, [["query: a"], ["query: a"], ["passage: b"]])
        self.assertEqual(e.get_embedding_dimension("intfloat/multilingual-e5-large"), 1024)

    def test_lang_weight(self):
        import hybrid_search as h
        with mock.patch.dict(os.environ, {"RAH_LANG_WEIGHTS": ""}):
            self.assertIsNone(h._lang_dense_weight("bonjour tout le monde"))
        with mock.patch.dict(os.environ, {"RAH_LANG_WEIGHTS": "fr=4"}):
            self.assertEqual(h._lang_dense_weight("Quelle est la capitale de la France et pourquoi ?"), 4.0)
            self.assertIsNone(h._lang_dense_weight("What is the capital of France and why?"))

    def test_int8_flag(self):
        import qdrant_hybrid_helper as q
        with mock.patch.dict(os.environ, {"RAH_QUANTIZE": ""}):
            self.assertIsNone(q._int8_quantization_client())
        with mock.patch.dict(os.environ, {"RAH_QUANTIZE": "int8"}):
            self.assertIsNotNone(q._int8_quantization_client())

    def test_scripts_in_sync(self):
        for sh, n in [("setup-rag-ingest.sh", "embedding_helper"), ("setup-rag-ingest.sh", "qdrant_hybrid_helper"), ("setup-rag-query.sh", "hybrid_search")]:
            s = open(os.path.join(ROOT, sh)).read(); m = f'cat > "$PROJECT_DIR/lib/{n}.py" << \'EOFPY\'\n'
            i = s.index(m) + len(m); j = s.index("\nEOFPY\n", i)
            self.assertEqual(s[i:j].rstrip("\n"), open(os.path.join(ROOT, "lib", n + ".py")).read().rstrip("\n"), n)

if __name__ == "__main__":
    unittest.main()
