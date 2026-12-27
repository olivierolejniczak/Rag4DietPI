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

    def test_collection_routing(self):
        import hybrid_search as h
        chunks = [
            {"collection": "maisons", "rerank_score": 0.75, "filepath": "documents/[MAISONS]/book/kubernetes.pdf"},
            {"collection": "maisons", "rerank_score": 0.70, "filepath": "documents/[MAISONS]/book/other.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.70, "filepath": "documents/[ARTICLES_LINUX]/apt-get.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.68, "filepath": "documents/[ARTICLES_LINUX]/apt-cache.pdf"},
        ]
        # Without anchor match, the mean of the two best scores picks the winner.
        self.assertEqual(h._rank_by_best_collection(chunks)[0]["collection"], "maisons")
        # Filename/path anchor bonus promotes the folder that matches the query.
        out = h._rank_by_best_collection(chunks, query="apt install")
        self.assertEqual([c["collection"] for c in out], ["articles_linux", "articles_linux", "maisons", "maisons"])
        # Winner without a path anchor: rank all collections by score together;
        # keep winner chunks, and other-folder chunks only if close to the best.
        mixed = [
            {"collection": "maisons", "rerank_score": 0.30, "filepath": "documents/[MAISONS]/book/other.pdf"},
            {"collection": "maisons", "rerank_score": 0.75, "filepath": "documents/[MAISONS]/book/guide.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.70, "filepath": "documents/[ARTICLES_LINUX]/weak.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.72, "filepath": "documents/[ARTICLES_LINUX]/manual.pdf"},
            {"collection": "maisons", "rerank_score": 0.73, "filepath": "documents/[MAISONS]/book/notes.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.74, "filepath": "documents/[ARTICLES_LINUX]/notes.pdf"},
        ]
        out = h._rank_by_best_collection(mixed, query="zfs repair")
        self.assertEqual([c["rerank_score"] for c in out], [0.75, 0.74, 0.73, 0.72, 0.30])
        self.assertEqual([c["collection"] for c in out], ["maisons", "articles_linux", "maisons", "articles_linux", "maisons"])
        # One collection: order is unchanged.
        only = [c for c in chunks if c["collection"] == "maisons"]
        self.assertEqual(h._rank_by_best_collection(only, query="apt"), only)

    def test_anchor_joined_path_token(self):
        import hybrid_search as h
        chunks = [
            {"collection": "articles_linux", "rerank_score": 0.59, "filepath": "documents/[Articles-Linux+]/820-2315.pdf"},
            {"collection": "articles_linux", "rerank_score": 0.57, "filepath": "documents/[Articles-Linux+]/820-2315.pdf"},
            {"collection": "maisons", "rerank_score": 0.54, "filepath": "documents/[MAISONS]/contrat-KevinBOUTAMINE/8-Reçu dépôt de garantie.docx"},
            {"collection": "maisons", "rerank_score": 0.50, "filepath": "documents/[MAISONS]/contrat-KevinBOUTAMINE/Quittance.docx"},
        ]
        out = h._rank_by_best_collection(chunks, query="Quel est le montant du dépôt de garantie de Kevin BOUTAMINE ?")
        self.assertEqual([c["collection"] for c in out][:2], ["maisons", "maisons"])

    def test_dictionary_web_filter(self):
        import query_main as q
        res = [{"url": "https://www.larousse.fr/dictionnaires/francais/depot"},
               {"url": "https://www.lerobert.com/definition/garantie"},
               {"url": "https://example.org/page"}]
        self.assertEqual(q._filter_web_results(res), [res[2]])

    def test_leading_citation_marker(self):
        import generation as g
        chunks = [{"text": "Le depot de garantie est de 420 euros."}]
        self.assertEqual(g.fix_citation_numbers("[1] Le depot de garantie est de 420 euros.", chunks),
                         "Le depot de garantie est de 420 euros [1].")

    def test_early_stop_rule(self):
        import query_main as q
        query = "Quel est le montant du dépôt de garantie de Kevin BOUTAMINE ?"
        good = [{"text": "Kevin BOUTAMINE a verse un depot de garantie de 420 euros."}]
        empty = [{"text": "Texte sans nom."}]
        # No gain + all entities found -> stop.
        self.assertTrue(q._should_stop_escalation(query, good, False))
        # Gain -> do not stop.
        self.assertFalse(q._should_stop_escalation(query, good, True))
        # Missing entities -> do not stop on the base rule.
        self.assertFalse(q._should_stop_escalation(query, empty, False))
        # No gain + entity coverage did not rise -> stop.
        zfs = "Comment réparer un disque ZFS sous FreeBSD ?"
        only_zfs = [{"text": "ZFS description and pool commands."}]
        self.assertTrue(q._should_stop_escalation(zfs, only_zfs, False, previous_coverage=0.5))
        # No gain but coverage rose (partial) -> do not stop.
        three = "Quel est le tarif de Kevin BOUTAMINE à Caen ?"
        partial = [{"text": "Kevin BOUTAMINE a payé."}]
        self.assertFalse(q._should_stop_escalation(three, partial, False, previous_coverage=0.0))
        # No gain + coverage unchanged -> stop.
        self.assertTrue(q._should_stop_escalation(three, partial, False, previous_coverage=2.0 / 3.0))

    def test_weak_tail_drop(self):
        import query_main as q
        chunks = [
            {"text": "a", "rerank_score": 0.39},
            {"text": "b", "rerank_score": 0.30},
            {"text": "c", "rerank_score": 0.289},
        ]
        self.assertEqual([c["text"] for c in q._drop_weak_tail(chunks)], ["a", "b"])
        # No rerank scores, or empty input: unchanged.
        plain = [{"text": "x"}]
        self.assertIs(q._drop_weak_tail(plain), plain)
        self.assertEqual(q._drop_weak_tail([]), [])

    def test_fallback_embedding_guard_and_prefix(self):
        import llm_helper as l
        class Resp:
            status_code = 200
            def __init__(self, vec): self._v = vec
            def json(self): return {"data": [{"embedding": self._v}]}
        sent = {}
        def fake_post(url, json=None, timeout=None):
            sent.update(json)
            return Resp([0.1, 0.2])
        env = {"FEATURE_FASTEMBED_ENABLED": "false", "EMBEDDING_DIMENSION": "1024",
               "RAH_QUERY_PREFIX": "query: ", "LLM_API_BASE": "http://127.0.0.1:11434/v1"}
        with mock.patch.dict(os.environ, env), mock.patch.object(l.requests, "post", fake_post):
            self.assertEqual(l.get_embedding("bonjour"), [])
            self.assertEqual(sent.get("input"), "query: bonjour")
            l.get_embedding("query: bonjour")
            self.assertEqual(sent.get("input"), "query: bonjour")
        with mock.patch.dict(os.environ, dict(env, EMBEDDING_DIMENSION="2")), mock.patch.object(l.requests, "post", fake_post):
            self.assertEqual(l.get_embedding("bonjour"), [0.1, 0.2])

    def test_scripts_in_sync(self):
        for sh, n in [("setup-rag-ingest.sh", "embedding_helper"), ("setup-rag-ingest.sh", "qdrant_hybrid_helper"), ("setup-rag-query.sh", "hybrid_search")]:
            s = open(os.path.join(ROOT, sh)).read(); m = f'cat > "$PROJECT_DIR/lib/{n}.py" << \'EOFPY\'\n'
            i = s.index(m) + len(m); j = s.index("\nEOFPY\n", i)
            self.assertEqual(s[i:j].rstrip("\n"), open(os.path.join(ROOT, "lib", n + ".py")).read().rstrip("\n"), n)

if __name__ == "__main__":
    unittest.main()
