"""Experimental ReAct-style agentic loop for the deep query tier.

Uses PydanticAI (chosen after a bake-off against smolagents ToolCallingAgent/
CodeAgent and tiny-agent-framework - see the agentic-experiment plan) to let
the model itself decide whether to call retrieve_documents / web_search or
answer directly, instead of always running the fixed classify -> decompose ->
HyDE -> retrieve -> rerank -> CRAG -> reflect sequence in query_main.py.

This module NEVER duplicates retrieval/web-search logic: both tools are thin
wrappers around the exact same primitives query_main.py already uses
(hybrid_search / hybrid_search_all_collections, web_search.search_web).

Any failure (missing dependency, backend error, usage-limit exceeded with no
final answer) is reported on stderr as `[agentic_deep] fallback: <reason>`
and run_agentic_deep() returns None so the caller can fall through to the
existing fixed pipeline (lib/query_main.py::main) unchanged.
"""
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_helper import get_config, reset_debug_info, get_debug_info
import llm_helper as _llm_helper_module
from hybrid_search import hybrid_search, hybrid_search_all_collections
from collection_utils import collection_for_source
from web_search import search_web
from query_enhancement import classify_query


def _int_env(key, default):
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)


def _gate_categories():
    """Parse AGENTIC_GATE_CATEGORIES (comma-separated, default 'factual').

    'all' disables the gate entirely (agentic loop runs for every category).
    Comparison run 2026-08-07 (tests/results/comparison-20260807-145846.md)
    showed the loop matches/beats the fixed pipeline on factual questions
    while being *faster*, but blows the >2x latency budget on comparative/
    multi-hop/procedural questions despite better answers there too - so the
    default gate routes only factual questions to the loop.
    """
    raw = os.environ.get("AGENTIC_GATE_CATEGORIES", "factual").lower().strip()
    if raw == "all":
        return None
    return {c.strip() for c in raw.split(",") if c.strip()}


SYSTEM_PROMPT = (
    "You are a research assistant answering questions about a fixed corpus "
    "of books. You do NOT have the corpus memorized and cannot see it "
    "unless you call retrieve_documents - never say you lack access to "
    "'the text' or 'the corpus' or ask the user to paste it; call "
    "retrieve_documents instead. Any question that refers to specific "
    "facts, quotes, names, chapters, or details 'in the text/corpus/book' "
    "REQUIRES at least one retrieve_documents call before you answer. If a "
    "question requires combining facts from multiple parts of the corpus, "
    "call retrieve_documents more than once with different, more specific "
    "queries. Use the web_search tool only if retrieval shows the corpus "
    "does not contain the answer and the question is about current/"
    "external information. Only skip retrieve_documents when the question "
    "is generic world knowledge with no reference to a specific text (e.g. "
    "'what is a metaphor'). Always answer in the same language as the "
    "question."
)


def run_agentic_deep(query: str, max_steps: int | None = None):
    """Run the agentic deep-tier loop for `query`.

    Returns a dict {"answer": str, "chunks": list, "path": "agentic-loop"}
    on success, or None on any failure (see module docstring) - callers must
    fall back to lib/query_main.py::main() when None is returned.
    """
    try:
        from pydantic_ai import Agent
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        from pydantic_ai.usage import UsageLimits
    except ImportError as e:
        print(f"[agentic_deep] fallback: pydantic-ai not installed ({e})", file=sys.stderr)
        return None

    if max_steps is None:
        max_steps = _int_env("AGENTIC_MAX_STEPS", 4)

    reset_debug_info()

    allowed = _gate_categories()
    if allowed is not None:
        category = classify_query(query)
        if category not in allowed:
            print(
                f"[agentic_deep] fallback: category '{category}' not in "
                f"AGENTIC_GATE_CATEGORIES {sorted(allowed)}",
                file=sys.stderr,
            )
            return None

    llm_config = get_config()
    collected_chunks = []
    base_collection = os.environ.get("COLLECTION_NAME", "documents")
    source = os.environ.get("SOURCE", "")
    web_search_enabled = os.environ.get("WEB_SEARCH_ENABLED", "true").lower() == "true"

    try:
        model = OpenAIChatModel(
            llm_config["llm_model"],
            provider=OpenAIProvider(base_url=llm_config["api_base"], api_key="not-needed"),
        )
        agent = Agent(model, system_prompt=SYSTEM_PROMPT)

        @agent.tool_plain
        def retrieve_documents(query: str, top_k: int = 5) -> str:
            """Search the document corpus for chunks relevant to `query`."""
            if source:
                chunks = hybrid_search(query, top_k=top_k, collection=collection_for_source(source, base_collection))
            else:
                chunks = hybrid_search_all_collections(query, top_k=top_k, base_collection=base_collection)
            collected_chunks.extend(chunks)
            if not chunks:
                return "No relevant documents found."
            parts = []
            for c in chunks:
                filename = c.get("filename", "unknown")
                text = (c.get("text") or "")[:800]
                parts.append(f"[{filename}] {text}")
            return "\n\n".join(parts)

        if web_search_enabled:
            @agent.tool_plain
            def web_search(query: str, max_results: int = 5) -> str:
                """Search the web when the corpus does not contain the answer."""
                results = search_web(query, max_results=max_results)
                for r in results:
                    collected_chunks.append({
                        "filename": r.get("source", r.get("url", "web")),
                        "text": r.get("content", ""),
                        "chunk_type": "web",
                        "source": r.get("url", ""),
                    })
                if not results:
                    return "No web results found."
                return "\n\n".join(f"[{r.get('title', 'web')}] {r.get('content', '')[:500]}" for r in results)

        t0 = time.time()
        result = agent.run_sync(query, usage_limits=UsageLimits(request_limit=max_steps))
        elapsed = time.time() - t0

        usage = result.usage
        _llm_helper_module._debug_info["llm_model"] = llm_config["llm_model"]
        _llm_helper_module._debug_info["llm_calls"] += getattr(usage, "requests", 1)
        _llm_helper_module._debug_info["llm_total_time"] += elapsed

        answer = str(result.output).strip()
        if not answer:
            print("[agentic_deep] fallback: empty answer from agent", file=sys.stderr)
            return None

        print(f"[agentic_deep] path: agentic-loop ({usage})", file=sys.stderr)
        return {"answer": answer, "chunks": collected_chunks, "path": "agentic-loop"}

    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        print(f"[agentic_deep] fallback: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _print_result(query, result, elapsed):
    debug_info = get_debug_info()
    print("============================================")
    print(f"Query: {query}")
    print(f"Path: {result['path']}")
    print("")
    print("=== Sources ===")
    for i, c in enumerate(result["chunks"], 1):
        filename = c.get("filename", "unknown")
        if c.get("chunk_type") == "web":
            print(f"  [{i}] WEB: {c.get('source', filename)}")
        else:
            print(f"  [{i}] {filename}")
    print("\n=== Debug Info ===")
    print(f"LLM: {debug_info['llm_model']} ({debug_info['llm_calls']} calls, {debug_info['llm_total_time']:.1f}s)")
    print(f"Total time: {elapsed:.1f}s")
    print("\n=== Answer ===")
    print(result["answer"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python agentic_deep.py 'your question'")
        sys.exit(1)
    query = sys.argv[1]
    t0 = time.time()
    result = run_agentic_deep(query)
    elapsed = time.time() - t0
    if result is None:
        print("[agentic_deep] fallback: falling through to fixed pipeline (query_main.main)", file=sys.stderr)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from query_main import main as query_main_main
        query_main_main(query)
    else:
        _print_result(query, result, elapsed)
