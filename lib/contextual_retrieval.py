"""Contextual Retrieval (Anthropic) - contextual

Prepends a short LLM-generated situating sentence to each chunk before it
is embedded, so the vector carries document/section context that the raw
chunk alone loses once split out of its document. Generated once at
ingestion time, using the cheapest model tier (quick, 1.5b) to keep the
added CPU cost low on a GPU-less machine. Only the text handed to the
embedder is contextualized - the payload text shown to the LLM/user at
query time is untouched (see ingest_main.py: display_text vs embed_text).

Feature: CONTEXTUAL_RETRIEVAL_ENABLED (contextual)
Introduced: contextual
Lifecycle: EXPERIMENTAL - disabled by default pending a RAGAS before/after
report on the local corpus (see task 1 of the veille GitHub roadmap).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_helper import llm_generate

_PROMPT_TEMPLATE = """Voici un extrait d'un document plus large :

<document>
{doc_excerpt}
</document>

Voici un passage precis a situer dans ce document :
<chunk>
{chunk_text}
</chunk>

Redige une phrase courte (1 a 2 phrases, moins de 40 mots) qui situe ce passage dans le document (sujet du document, section concernee, de quoi parle le passage). Reponds uniquement avec cette phrase, dans la meme langue que le document, sans preambule ni guillemets."""


def _int_env(key, default):
    """int() d'une var d'env, tolerant une valeur absente/vide/invalide."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)


def is_enabled():
    return os.environ.get("CONTEXTUAL_RETRIEVAL_ENABLED", "false").lower() == "true"


def generate_chunk_context(document_text, chunk_text, debug=False):
    """Renvoie une phrase de contexte pour chunk_text au sein de document_text.

    Best-effort : toute erreur (backend indisponible, timeout, reponse vide)
    renvoie "" plutot que de faire echouer l'ingestion - l'enrichissement
    contextuel ne doit jamais etre un point de defaillance dur du pipeline.
    """
    doc_chars = _int_env("CONTEXTUAL_RETRIEVAL_DOC_CHARS", 2000)
    max_tokens = _int_env("CONTEXTUAL_RETRIEVAL_MAX_TOKENS", 60)
    timeout = _int_env("CONTEXTUAL_RETRIEVAL_TIMEOUT", 60)
    model_override = os.environ.get("CONTEXTUAL_RETRIEVAL_MODEL", "rag-quick")

    prompt = _PROMPT_TEMPLATE.format(
        doc_excerpt=document_text[:doc_chars],
        chunk_text=chunk_text[:1500],
    )

    try:
        context = llm_generate(
            prompt,
            max_tokens=max_tokens,
            timeout=timeout,
            temperature=0.1,
            model_override=model_override,
        )
    except Exception as exc:
        if debug:
            print(f"    [contextual] generation failed: {exc}")
        return ""

    if not context:
        return ""
    return context.strip().strip('"')


def contextualize_chunks(document_text, chunks, debug=False):
    """Ajoute embed_text (contexte + texte) a chaque chunk, in place.

    chunks[i]["text"] reste le texte affiche/prompte a l'utilisateur.
    chunks[i]["embed_text"] est ce qui doit etre passe a l'embedder (dense
    et sparse). chunks[i]["context"] garde la phrase generee, pour
    inspection/debug. Si la generation echoue pour un chunk donne,
    embed_text retombe sur le texte brut (pas de degradation silencieuse
    de l'embedding).
    """
    for i, chunk in enumerate(chunks, 1):
        context = generate_chunk_context(document_text, chunk["text"], debug=debug)
        chunk["context"] = context
        if context:
            chunk["embed_text"] = f"{context}\n\n{chunk['text']}"
        else:
            chunk["embed_text"] = chunk["text"]
        if debug:
            print(f"    [contextual] chunk {i}/{len(chunks)}: {context[:80] or '(vide, repli texte brut)'}")
    return chunks
