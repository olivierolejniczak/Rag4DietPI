"""V2.4-c experiment: query rewriting (c1) or decomposition (c2) before the V2.2 retrieval.

Variants come from the unmodified lib/query_enhancement (rewrite_query_multi / decompose_query, rag-quick);
each variant is retrieved like V2.2 (WeightedRrf) and the lists are fused by plain RRF. Variants are cached
in a jsonl (reproducible, resumable)."""
import json
import os
from contextlib import nullcontext

from .baseline import LIB_DIR
from .weighted import RANK0, RRF_K, WeightedRrf

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rewrite", "variants.jsonl")


class Rewritten(WeightedRrf):
    def __init__(self, collection, dense_weight, mode, **kw):
        super().__init__(collection, dense_weight, **kw)
        import sys
        os.environ.update(LLM_MODEL_QUICK="rag-quick", QUERY_MODE_ACTIVE="quick")
        if LIB_DIR not in sys.path:
            sys.path.insert(0, LIB_DIR)
        import query_enhancement
        self.mode = mode
        self._make = query_enhancement.rewrite_query_multi if mode == "rewrite" else query_enhancement.decompose_query
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        self.cache = {}
        if os.path.exists(CACHE):
            for line in open(CACHE, encoding="utf-8"):
                r = json.loads(line)
                self.cache[(r["mode"], r["query"])] = r["variants"]
        self.config |= {"route": f"{mode} variants + dense/SPLADE weighted RRF, fused by RRF", "variant_model": "rag-quick"}
        self.stats = {"queries": 0, "with_variants": 0, "variants": 0}

    def variants(self, query):
        key = (self.mode, query)
        if key not in self.cache:
            vs = [v for v in (self._make(query) or []) if v != query]
            self.cache[key] = vs
            with open(CACHE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"mode": self.mode, "query": query, "variants": vs}, ensure_ascii=False) + "\n")
        return self.cache[key]

    def search(self, query, k):
        timer = self.timer
        with timer.stage("llm_variants") if timer else nullcontext():
            vs = self.variants(query)
        self.stats["queries"] += 1
        self.stats["with_variants"] += bool(vs)
        self.stats["variants"] += len(vs)
        self.config["variant_stats"] = self.stats
        score = {}
        for q in [query] + vs:
            for r, src in enumerate(super().search(q, k)):
                score[src] = score.get(src, 0.0) + 1.0 / (RRF_K + RANK0 + r)
        return [s for s, _ in sorted(score.items(), key=lambda t: -t[1])[:k]]
