"""In-memory BM25, stdlib only. A stand-in to exercise the harness: its scores
say nothing about Qdrant BM25 and must not be used for KEEP/REVERT."""
import math
import re
from collections import Counter


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class MemoryBM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b, self.docs = k1, b, {}

    def upsert(self, doc_id, text):
        self.docs[doc_id] = Counter(tokenize(text))

    def delete(self, doc_id):
        self.docs.pop(doc_id, None)

    def search(self, query, k):
        n = len(self.docs)
        if not n:
            return []
        avg = sum(sum(c.values()) for c in self.docs.values()) / n or 1
        scores = Counter()
        for term in set(tokenize(query)):
            df = sum(term in c for c in self.docs.values())
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, counts in self.docs.items():
                tf = counts[term]
                if tf:
                    norm = self.k1 * (1 - self.b + self.b * sum(counts.values()) / avg)
                    scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]
