"""
Structured Extraction Mode (System)

Extract specific information from entire documents:
- People and roles
- Dates and amounts
- Company names
- Custom entities

Unlike RAG (answers questions), extraction returns structured lists.
"""

import os
import sys
import json
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import List, Dict, Optional

from llm_helper import ResponseFormat  # centralized structured-output type
from dotenv import load_dotenv

load_dotenv("config.env")


def get_llm_response(prompt: str, timeout: int = 120,
                     response_format: Optional[ResponseFormat] = None) -> str:
    """Get LLM response via the shared llm_helper (llama-swap)."""
    from llm_helper import llm_generate

    result = llm_generate(prompt, max_tokens=1000, timeout=timeout,
                          temperature=0.1, response_format=response_format)
    return result or ""


def extract_json_from_response(response: str) -> List[Dict]:
    """Parse JSON from LLM response, handling common issues."""
    
    # Try to find JSON array in response
    json_match = re.search(r'\[[\s\S]*?\]', response)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    
    # Try parsing whole response
    try:
        result = json.loads(response)
        if isinstance(result, list):
            return result
        elif isinstance(result, dict):
            return [result]
    except json.JSONDecodeError:
        pass
    
    # Fallback: extract bullet points
    items = []
    for line in response.split('\n'):
        line = line.strip()
        if line.startswith(('- ', '* ', '• ')):
            items.append({"value": line[2:].strip()})
        elif re.match(r'^\d+[\.\)]\s+', line):
            items.append({"value": re.sub(r'^\d+[\.\)]\s+', '', line)})
    
    return items


def similar(a: str, b: str) -> float:
    """Simple similarity ratio between two strings."""
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    
    # Character-based similarity
    a_chars = set(a)
    b_chars = set(b)
    
    if not a_chars or not b_chars:
        return 0.0
    
    intersection = len(a_chars & b_chars)
    union = len(a_chars | b_chars)
    
    return intersection / union


def deduplicate(items: List[Dict], threshold: float = None) -> List[Dict]:
    """Remove near-duplicate items."""
    threshold = threshold or float(os.environ.get("EXTRACTION_DEDUP_THRESHOLD", "0.85"))
    
    unique = []
    seen_strings = []
    
    for item in items:
        item_str = json.dumps(item, sort_keys=True).lower()
        
        is_dup = False
        for seen in seen_strings:
            if similar(item_str, seen) >= threshold:
                is_dup = True
                break
        
        if not is_dup:
            unique.append(item)
            seen_strings.append(item_str)
    
    return unique


def extract_from_chunk(chunk: str, extraction_prompt: str) -> List[Dict]:
    """Extract items from a single chunk."""
    
    prompt = f"""{extraction_prompt}

DOCUMENT SECTION:
{chunk}

Extract as JSON list. Each item should have relevant fields.
If nothing found, return empty list: []
Only return the JSON, no explanation.

JSON:"""
    
    # Sortie structuree : impose un tableau JSON d'objets (champs libres, definis
    # par la requete d'extraction). Garantit un JSON parsable ;
    # extract_json_from_response reste en filet de securite.
    schema = {"type": "json_schema", "json_schema": {"name": "extractions", "schema": {
        "type": "array", "items": {"type": "object", "additionalProperties": True}}}}
    response = get_llm_response(prompt, response_format=schema)
    return extract_json_from_response(response)


def extract_from_document(
    file_path: str,
    extraction_prompt: str,
    progress_callback=None
) -> dict:
    """
    Extract structured information from entire document.
    
    Args:
        file_path: Path to document
        extraction_prompt: What to extract (e.g., "List all people and their roles")
        progress_callback: Optional callback(current, total)
    
    Returns:
        dict with extractions and metadata
    """
    from document_loader import load_and_chunk_document
    
    chunk_size = int(os.environ.get("EXTRACTION_CHUNK_SIZE", "3000"))
    
    # Load document
    chunks, metadata = load_and_chunk_document(file_path, chunk_size=chunk_size)
    
    if not chunks:
        return {
            "extractions": [],
            "metadata": metadata,
            "chunks_processed": 0
        }
    
    # Extract from each chunk
    all_extractions = []
    
    for i, chunk in enumerate(chunks):
        items = extract_from_chunk(chunk, extraction_prompt)
        all_extractions.extend(items)
        
        if progress_callback:
            progress_callback(i + 1, len(chunks))
    
    # Deduplicate
    unique = deduplicate(all_extractions)
    
    return {
        "extractions": unique,
        "metadata": metadata,
        "chunks_processed": len(chunks),
        "raw_count": len(all_extractions),
        "dedup_count": len(unique)
    }


# Common extraction templates
EXTRACTION_TEMPLATES = {
    "people": "List all people mentioned with their roles or titles",
    "companies": "List all company or organization names",
    "dates": "List all dates and what they refer to",
    "amounts": "List all monetary amounts or quantities with context",
    "locations": "List all locations, cities, countries, or addresses",
    "contacts": "List all email addresses, phone numbers, or contact info",
}


def get_extraction_prompt(query: str) -> str:
    """Convert user query to extraction prompt."""
    query_lower = query.lower()
    
    for key, template in EXTRACTION_TEMPLATES.items():
        if key in query_lower:
            return template
    
    return query


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 2:
        file_path = sys.argv[1]
        query = " ".join(sys.argv[2:])
        
        prompt = get_extraction_prompt(query)
        print(f"Extracting from: {file_path}")
        print(f"Prompt: {prompt}")
        print("=" * 50)
        
        def progress(current, total):
            print(f"[{current}/{total}] Processing...")
        
        result = extract_from_document(file_path, prompt, progress)
        
        print("=" * 50)
        print(f"Chunks: {result['chunks_processed']}")
        print(f"Raw extractions: {result['raw_count']}")
        print(f"After dedup: {result['dedup_count']}")
        print("")
        print("EXTRACTIONS:")
        for item in result['extractions']:
            print(f"  - {json.dumps(item)}")
    else:
        print("Usage: python extraction.py <file_path> <what to extract>")
        print("")
        print("Examples:")
        print("  python extraction.py contract.pdf list all people")
        print("  python extraction.py invoice.pdf extract amounts")
