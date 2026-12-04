"""
Map/Reduce Summarization for Long Documents (System)

Pattern:
1. MAP: Split document into chunks, summarize each
2. REDUCE: Combine summaries iteratively until one remains

Use when:
- User asks to summarize entire document
- Document is too long for single LLM context
- Need comprehensive coverage (not just top-K chunks)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import List, Optional
from dotenv import load_dotenv

load_dotenv("config.env")


def get_llm_response(prompt: str, timeout: int = None) -> str:
    """Get LLM response via the shared llm_helper (Ollama)."""
    from llm_helper import llm_generate

    timeout = timeout or int(os.environ.get("MAPREDUCE_CHUNK_TIMEOUT", "120"))
    result = llm_generate(prompt, max_tokens=500, timeout=timeout, temperature=0.3)
    return result if result is not None else "[Error: LLM request failed]"


def map_phase(chunks: List[str], progress_callback=None) -> List[str]:
    """
    MAP: Summarize each chunk independently.
    
    Args:
        chunks: List of text chunks
        progress_callback: Optional callback(current, total, chunk_summary)
    
    Returns:
        List of chunk summaries
    """
    summaries = []
    total = len(chunks)
    
    for i, chunk in enumerate(chunks):
        prompt = f"""Summarize this section (part {i+1}/{total}) in 3-5 sentences.
Focus on key facts, names, dates, and important details.

TEXT:
{chunk}

SUMMARY:"""
        
        summary = get_llm_response(prompt)
        summaries.append(summary)
        
        if progress_callback:
            progress_callback(i + 1, total, summary)
    
    return summaries


def reduce_phase(summaries: List[str], batch_size: int = None) -> str:
    """
    REDUCE: Combine summaries iteratively until one remains.
    
    Args:
        summaries: List of chunk summaries
        batch_size: Number of summaries to combine per iteration
    
    Returns:
        Final unified summary
    """
    if not summaries:
        return "No content to summarize."
    
    if len(summaries) == 1:
        return summaries[0]
    
    batch_size = batch_size or int(os.environ.get("MAPREDUCE_BATCH_SIZE", "3"))
    
    current = summaries
    iteration = 0
    
    while len(current) > 1:
        iteration += 1
        combined = []
        
        for i in range(0, len(current), batch_size):
            batch = current[i:i + batch_size]
            
            if len(batch) == 1:
                combined.append(batch[0])
                continue
            
            batch_text = "\n\n---\n\n".join(batch)
            
            prompt = f"""Combine these {len(batch)} summaries into ONE coherent summary.
Preserve key facts and important details. Remove redundancy.

SUMMARIES:
{batch_text}

UNIFIED SUMMARY:"""
            
            unified = get_llm_response(prompt)
            combined.append(unified)
        
        current = combined
    
    return current[0]


def map_reduce_summarize(
    file_path: str,
    query: str = "Summarize this document",
    progress_callback=None
) -> dict:
    """
    Summarize entire document using map/reduce pattern.
    
    Args:
        file_path: Path to document
        query: Optional specific summarization request
        progress_callback: Optional callback for progress updates
    
    Returns:
        dict with summary and metadata
    """
    from document_loader import load_and_chunk_document
    
    # Load and chunk document
    chunks, metadata = load_and_chunk_document(file_path)
    
    if not chunks:
        return {
            "summary": "Could not extract text from document.",
            "metadata": metadata,
            "chunks_processed": 0
        }
    
    # MAP phase
    if progress_callback:
        progress_callback("map_start", len(chunks), None)
    
    summaries = map_phase(chunks, progress_callback)
    
    # REDUCE phase
    if progress_callback:
        progress_callback("reduce_start", len(summaries), None)
    
    final_summary = reduce_phase(summaries)
    
    # If specific query, refine the summary
    if query and query.lower() not in ["summarize", "summary", "résumé"]:
        refine_prompt = f"""Based on this document summary, answer the specific request.

SUMMARY:
{final_summary}

REQUEST: {query}

ANSWER:"""
        final_summary = get_llm_response(refine_prompt)
    
    return {
        "summary": final_summary,
        "metadata": metadata,
        "chunks_processed": len(chunks),
        "summaries_generated": len(summaries)
    }


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        query = sys.argv[2] if len(sys.argv) > 2 else "Summarize this document"
        
        def progress(current, total, summary):
            if isinstance(current, str):
                print(f"[{current}] {total}")
            else:
                print(f"[MAP {current}/{total}] {summary[:80] if summary else ''}...")
        
        print(f"Summarizing: {file_path}")
        print("=" * 50)
        
        result = map_reduce_summarize(file_path, query, progress)
        
        print("=" * 50)
        print(f"Chunks: {result['chunks_processed']}")
        print(f"Summaries: {result['summaries_generated']}")
        print("")
        print("FINAL SUMMARY:")
        print(result['summary'])
    else:
        print("Usage: python map_reduce.py <file_path> [query]")
