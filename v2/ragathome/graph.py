"""V2.3 experiment: entity co-occurrence graph between articles, used to expand the e5+SPLADE fusion.

Graph: article A -- article B when they share an entity (capitalised word sequence, df in [2, MAX_DF], so
sentence-start words and generic names drop out). Provenance: the shared entities, and both article ids.
Expansion: the first `seeds` articles of the reference ranking add a bonus to their `per_seed` best neighbours
(shared-entity idf, normalised by the best neighbour). Reference ranks are kept; bonus only reorders / inserts.
"""
import math
import re
import time

from .baseline import QdrantBaseline
from .datasets import SEP

ENTITY = re.compile(r"\b[A-Z][\w'’.-]*(?:\s+[A-Z][\w'’.-]*)*")
MAX_DF = 20
BONUS = 0.25  # fixed before measuring: a full-overlap neighbour of the top seed ~ reference rank 2


def entities(text):
    return {m.group(0).strip(" .'’-").lower() for m in ENTITY.finditer(text)} - {""}


class Graph:
    def __init__(self, docs):
        t0 = time.perf_counter()
        ents = {d["id"]: entities(d["title"] + "\n" + d["text"]) for d in docs}
        df = {}
        for es in ents.values():
            for e in es:
                df[e] = df.get(e, 0) + 1
        self.idf = {e: math.log(len(docs) / n) for e, n in df.items() if 2 <= n <= MAX_DF}
        self.docs_of = {}
        for d, es in ents.items():
            for e in es & self.idf.keys():
                self.docs_of.setdefault(e, []).append(d)
        self.ents = {d: es & self.idf.keys() for d, es in ents.items()}
        self.stats = {"articles": len(docs), "entities": len(self.idf),
                      "edges": sum(len(v) * (len(v) - 1) // 2 for v in self.docs_of.values()),
                      "build_s": round(time.perf_counter() - t0, 2)}

    def neighbours(self, doc, n):
        """[(doc, score, shared entities)] best first, score = sum idf of shared entities."""
        sc, why = {}, {}
        for e in self.ents.get(doc, ()):
            for o in self.docs_of[e]:
                if o != doc:
                    sc[o] = sc.get(o, 0.0) + self.idf[e]
                    why.setdefault(o, []).append(e)
        return [(o, s, why[o]) for o, s in sorted(sc.items(), key=lambda t: (-t[1], t[0]))[:n]]


class GraphExpand(QdrantBaseline):
    def __init__(self, collection, docs, seeds=5, per_seed=5, **kw):
        super().__init__(collection, **kw)
        self.graph, self.seeds, self.per_seed = Graph(docs), seeds, per_seed
        self.config |= {"graph": self.graph.stats, "graph_seeds": seeds, "graph_per_seed": per_seed, "graph_bonus": BONUS}

    def reset(self):
        raise RuntimeError("graph expansion queries an existing collection; use --reuse-index")

    def upsert_many(self, items, timer=None):
        if items:
            raise RuntimeError(f"{len(items)} passages missing from {self.collection}")

    def search(self, query, k):
        chunks = super().search(query, k)
        first, order = {}, []
        for c in chunks:
            d = c.rsplit(SEP, 1)[0]
            if d not in first:
                first[d] = c
                order.append(d)
        score = {d: 1.0 / (2 + r) for r, d in enumerate(order)}
        for r, s in enumerate(order[:self.seeds]):
            nb = self.graph.neighbours(s, self.per_seed)
            top = nb[0][1] if nb else 1.0
            for o, w, _ in nb:
                score[o] = score.get(o, 0.0) + BONUS * (1.0 / (1 + r)) * w / top
                first.setdefault(o, f"{o}{SEP}0")
        return [first[d] for d in sorted(score, key=lambda d: -score[d])]
