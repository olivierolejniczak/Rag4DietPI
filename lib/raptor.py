"""RAPTOR-lite: recursive hierarchical summarization for long documents.

Feature: RAPTOR_ENABLED (raptor)
Introduced: raptor
Lifecycle: EXPERIMENTAL - disabled by default pending a cost/benefit report
on the local corpus (veille GitHub roadmap, tache 3).

Builds a small tree of LLM-generated cluster summaries on top of a
document's leaf chunks, so a multi-section synthesis question can be
answered from a single summary node instead of requiring the retriever to
piece together many scattered leaf chunks (parthsarthi03/raptor). Only
applied above a document length threshold (RAPTOR_MIN_CHARS) to keep the
added CPU cost bounded, and only ever uses the quick/default tier (never
deep) for the recursive summarization passes - clustering is a lightweight
numpy k-means (no sklearn dependency) since a single document only ever
produces a handful of chunks to cluster.
"""

import math
import os

import numpy as np

from embedding_helper import get_embeddings_batch
from llm_helper import llm_generate

_SUMMARY_PROMPT = """Voici plusieurs passages d'un meme document :

{joined}

Redige un resume synthetique (5 a 8 phrases) qui couvre les points cles communs a ces passages, dans la meme langue que les passages. Reponds uniquement avec le resume, sans preambule."""


def _int_env(key, default):
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)


def is_enabled():
    return os.environ.get("RAPTOR_ENABLED", "false").lower() == "true"


def should_apply(document_text):
    """Length-gated: RAPTOR only pays for itself on long, multi-section
    documents - never run it on the whole corpus (contrainte negative)."""
    min_chars = _int_env("RAPTOR_MIN_CHARS", 40000)
    return len(document_text or "") >= min_chars


def _kmeans(vectors, k, iters=15, seed=42):
    rng = np.random.default_rng(seed)
    X = np.array(vectors, dtype=float)
    n = len(X)
    k = max(1, min(k, n))
    centroid_idx = rng.choice(n, k, replace=False)
    centroids = X[centroid_idx]
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for i in range(k):
            members = X[labels == i]
            if len(members):
                centroids[i] = members.mean(axis=0)
    return labels


def _summarize_cluster(texts, model, max_tokens, timeout, debug=False):
    joined = "\n\n---\n\n".join(t[:1500] for t in texts)[:6000]
    prompt = _SUMMARY_PROMPT.format(joined=joined)
    try:
        summary = llm_generate(
            prompt, max_tokens=max_tokens, timeout=timeout, temperature=0.2,
            model_override=model,
        )
    except Exception as exc:
        if debug:
            print(f"    [raptor] summarization failed: {exc}")
        return ""
    return (summary or "").strip()


def build_tree(leaf_chunks, debug=False):
    """Build recursive cluster summaries over leaf_chunks (dicts with "text").

    Returns a flat list of extra chunk dicts (chunk_type="raptor_summary",
    tagged with their tree layer) to ingest alongside the leaves - never
    mutates leaf_chunks.
    """
    model = os.environ.get("RAPTOR_MODEL", "rag-quick")
    if model not in ("rag-quick", "rag-default"):
        # contrainte negative: RAPTOR must never run on the deep tier
        model = "rag-quick"
    cluster_size = max(2, _int_env("RAPTOR_CLUSTER_SIZE", 5))
    max_layers = _int_env("RAPTOR_MAX_LAYERS", 3)
    max_tokens = _int_env("RAPTOR_SUMMARY_MAX_TOKENS", 200)
    timeout = _int_env("RAPTOR_SUMMARY_TIMEOUT", 90)

    extra_chunks = []
    current_texts = [c["text"] for c in leaf_chunks]
    layer = 1

    while len(current_texts) > cluster_size and layer <= max_layers:
        embeddings = get_embeddings_batch(current_texts)
        k = max(1, math.ceil(len(current_texts) / cluster_size))
        if k >= len(current_texts):
            break
        labels = _kmeans(embeddings, k)

        next_texts = []
        for cluster_id in range(k):
            members = [t for t, lbl in zip(current_texts, labels) if lbl == cluster_id]
            if not members:
                continue
            summary = _summarize_cluster(members, model, max_tokens, timeout, debug=debug)
            if not summary:
                continue
            extra_chunks.append({
                "text": summary,
                "char_count": len(summary),
                "type": "raptor_summary",
                "raptor_layer": layer,
                "raptor_source_count": len(members),
            })
            next_texts.append(summary)

        if debug:
            print(f"    [raptor] layer {layer}: {len(current_texts)} chunks -> {len(next_texts)} summaries")

        if not next_texts or len(next_texts) >= len(current_texts):
            break  # no compression happening this layer - stop, avoid infinite loop
        current_texts = next_texts
        layer += 1

    return extra_chunks
