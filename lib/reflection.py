"""
Self-Reflection and Answer Verification (System)

Verify LLM answers are grounded in retrieved context:
1. Generate initial answer
2. Check if answer is supported by context
3. Retry or abstain if verification fails

Reduces hallucination and improves answer quality.
"""

import os
import sys
import json
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import Dict, List, Optional, Tuple

from llm_helper import ResponseFormat  # centralized structured-output type
from dotenv import load_dotenv

load_dotenv("config.env")


def get_llm_response(prompt: str, timeout: int = 180,
                     response_format: Optional[ResponseFormat] = None) -> str:
    """Get LLM response via the shared llm_helper (llama-swap)."""
    from llm_helper import llm_generate

    result = llm_generate(prompt, max_tokens=1000, timeout=timeout,
                          temperature=0.2, response_format=response_format)
    return result or ""


def is_high_stakes_query(query: str) -> bool:
    """Check if query involves high-stakes topics requiring verification."""
    keywords_str = os.environ.get(
        "REFLECTION_KEYWORDS",
        "legal,contract,medical,financial,compliance,regulation"
    )
    keywords = [k.strip().lower() for k in keywords_str.split(",")]
    
    query_lower = query.lower()
    return any(kw in query_lower for kw in keywords)


def should_verify(query: str) -> bool:
    """Determine if answer should be verified."""
    always_verify = os.environ.get("REFLECTION_ALWAYS", "false").lower() == "true"
    
    if always_verify:
        return True
    
    return is_high_stakes_query(query)


def verify_answer(
    query: str,
    answer: str,
    context: str
) -> Dict:
    """
    Verify if answer is grounded in context.
    
    Returns:
        dict with grounded (bool), confidence (float), issues (list)
    """
    prompt = f"""You are a fact-checker. Verify if this answer is correct and grounded.

CONTEXT (source documents):
{context[:6000]}

QUESTION: {query}

ANSWER TO VERIFY: {answer}

Check:
1. Is every claim in the answer supported by the context?
2. Does the answer contradict anything in the context?
3. Are there unsupported assumptions?

Respond with ONLY this JSON format:
{{"grounded": true, "confidence": 0.8, "issues": []}}

Or if problems found:
{{"grounded": false, "confidence": 0.3, "issues": ["claim X not in context", "contradicts Y"]}}

JSON:"""
    
    # Sortie structuree : schema de verdict impose au modele -> JSON toujours
    # valide (grounded/confidence/issues). Le parsing regex reste en filet.
    schema = {"type": "json_schema", "json_schema": {"name": "verification", "schema": {
        "type": "object",
        "properties": {"grounded": {"type": "boolean"},
                       "confidence": {"type": "number"},
                       "issues": {"type": "array", "items": {"type": "string"}}},
        "required": ["grounded", "confidence", "issues"],
        "additionalProperties": False}}}
    response = get_llm_response(prompt, response_format=schema)

    # Parse JSON from response
    try:
        # Find JSON in response
        json_match = re.search(r'\{[\s\S]*?\}', response)
        if json_match:
            result = json.loads(json_match.group())
            return {
                "grounded": bool(result.get("grounded", False)),
                "confidence": float(result.get("confidence", 0.5)),
                "issues": result.get("issues", [])
            }
    except (json.JSONDecodeError, ValueError):
        pass
    
    # Fallback: simple heuristics
    response_lower = response.lower()
    
    if "not grounded" in response_lower or "not supported" in response_lower:
        return {"grounded": False, "confidence": 0.3, "issues": ["Verification uncertain"]}
    
    if "grounded" in response_lower or "supported" in response_lower:
        return {"grounded": True, "confidence": 0.7, "issues": []}
    
    return {"grounded": True, "confidence": 0.5, "issues": ["Could not parse verification"]}


def generate_with_retry(
    query: str,
    context: str,
    issues: List[str]
) -> str:
    """Generate corrected answer addressing verification issues."""
    
    prompt = f"""Previous answer had issues: {', '.join(issues)}

Please provide a corrected answer that:
- Only uses information from the context
- Addresses the identified issues
- Says "I don't have enough information" if context is insufficient

CONTEXT:
{context[:6000]}

QUESTION: {query}

CORRECTED ANSWER:"""
    
    return get_llm_response(prompt)


def generate_with_reflection(
    query: str,
    chunks: List[Dict],
    initial_answer: str = None
) -> Dict:
    """
    Generate answer with optional self-verification.
    
    Args:
        query: User question
        chunks: Retrieved context chunks
        initial_answer: Pre-generated answer (optional)
    
    Returns:
        dict with answer, verified (bool), confidence, retries
    """
    enabled = os.environ.get("REFLECTION_ENABLED", "true").lower() == "true"
    threshold = float(os.environ.get("REFLECTION_CONFIDENCE_THRESHOLD", "0.7"))
    max_retries = int(os.environ.get("REFLECTION_MAX_RETRIES", "1"))
    
    # Build context from chunks
    context = "\n\n".join([
        c.get("text", c.get("content", str(c)))
        for c in chunks
    ])
    
    # Generate initial answer if not provided
    if initial_answer is None:
        prompt = f"""Based on this context, answer the question.

CONTEXT:
{context[:8000]}

QUESTION: {query}

ANSWER:"""
        initial_answer = get_llm_response(prompt)
    
    result = {
        "answer": initial_answer,
        "verified": False,
        "confidence": 1.0,
        "retries": 0,
        "issues": []
    }
    
    # Skip verification if disabled or not needed
    if not enabled or not should_verify(query):
        return result
    
    # Verify the answer
    verification = verify_answer(query, initial_answer, context)
    
    result["confidence"] = verification["confidence"]
    result["issues"] = verification["issues"]
    
    if verification["grounded"] and verification["confidence"] >= threshold:
        result["verified"] = True
        return result
    
    # Retry if verification failed
    for retry in range(max_retries):
        result["retries"] = retry + 1
        
        corrected = generate_with_retry(query, context, verification["issues"])
        
        # Verify corrected answer
        verification = verify_answer(query, corrected, context)
        
        if verification["grounded"] and verification["confidence"] >= threshold:
            result["answer"] = corrected
            result["verified"] = True
            result["confidence"] = verification["confidence"]
            result["issues"] = verification["issues"]
            return result
    
    # Return best attempt even if not fully verified
    if verification["confidence"] > result["confidence"]:
        result["answer"] = corrected
        result["confidence"] = verification["confidence"]
        result["issues"] = verification["issues"]
    
    return result


if __name__ == "__main__":
    # Test verification
    test_context = """
    ACME Corporation was founded in 2015 by John Smith.
    The company is headquartered in Paris, France.
    Current CEO is Marie Dupont, who joined in 2020.
    Annual revenue for 2023 was 50 million euros.
    """
    
    test_chunks = [{"text": test_context}]
    
    # Test grounded answer
    print("Test 1: Grounded answer")
    result = generate_with_reflection(
        "Who is the CEO of ACME?",
        test_chunks,
        "Marie Dupont is the CEO of ACME."
    )
    print(f"  Answer: {result['answer']}")
    print(f"  Verified: {result['verified']}")
    print(f"  Confidence: {result['confidence']}")
    
    print("")
    
    # Test potentially hallucinated answer
    print("Test 2: Potentially hallucinated")
    result = generate_with_reflection(
        "What products does ACME sell?",
        test_chunks,
        "ACME sells cloud software and consulting services."
    )
    print(f"  Answer: {result['answer']}")
    print(f"  Verified: {result['verified']}")
    print(f"  Confidence: {result['confidence']}")
    print(f"  Issues: {result['issues']}")
