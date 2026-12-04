"""
Document Loader for Map/Reduce and Extraction Operations (System)

Provides utilities to load entire documents for:
- Map/Reduce summarization
- Structured extraction
- Full-document processing

Unlike RAG retrieval (top-K chunks), these operations need ALL content.
"""

import os
import sys

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv

load_dotenv("config.env")


def load_document_text(file_path: str) -> str:
    """
    Load entire document as plain text.
    
    Args:
        file_path: Path to document (PDF, DOCX, TXT, etc.)
    
    Returns:
        Full text content of document
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")
    
    ext = os.path.splitext(file_path)[1].lower()
    
    # Plain text files
    if ext in ['.txt', '.md', '.csv', '.json']:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    # Use Unstructured.io for other formats
    try:
        from unstructured.partition.auto import partition
        
        elements = partition(
            filename=file_path,
            strategy="auto",
            languages=["eng", "fra"]
        )
        
        text_parts = []
        for elem in elements:
            text = str(elem).strip()
            if text:
                text_parts.append(text)
        
        return "\n\n".join(text_parts)
    
    except Exception as e:
        raise RuntimeError(f"Failed to load document: {e}")


def chunk_text(text: str, chunk_size: int = 4000, overlap: int = 200) -> List[str]:
    """
    Split text into chunks for map phase.
    
    Args:
        text: Full document text
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks for context continuity
    
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + chunk_size
        
        # Try to break at paragraph or sentence boundary
        if end < text_len:
            # Look for paragraph break
            para_break = text.rfind('\n\n', start + chunk_size // 2, end + 200)
            if para_break > start:
                end = para_break
            else:
                # Look for sentence break
                for sep in ['. ', '.\n', '? ', '!\n']:
                    sent_break = text.rfind(sep, start + chunk_size // 2, end + 100)
                    if sent_break > start:
                        end = sent_break + len(sep)
                        break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start with overlap
        start = end - overlap if end < text_len else text_len
    
    return chunks


def load_and_chunk_document(
    file_path: str,
    chunk_size: int = None,
    overlap: int = 200
) -> Tuple[List[str], Dict]:
    """
    Load document and split into chunks for processing.
    
    Args:
        file_path: Path to document
        chunk_size: Chunk size (uses config default if None)
        overlap: Overlap between chunks
    
    Returns:
        Tuple of (chunks list, metadata dict)
    """
    # Get chunk size from config or use default
    if chunk_size is None:
        chunk_size = int(os.environ.get("MAPREDUCE_CHUNK_SIZE", "4000"))
    
    # Load full text
    full_text = load_document_text(file_path)
    
    # Get metadata
    file_size = os.path.getsize(file_path)
    char_count = len(full_text)
    
    # Chunk the text
    chunks = chunk_text(full_text, chunk_size, overlap)
    
    metadata = {
        "file_path": file_path,
        "file_name": os.path.basename(file_path),
        "file_size": file_size,
        "char_count": char_count,
        "chunk_count": len(chunks),
        "chunk_size": chunk_size
    }
    
    return chunks, metadata


def detect_intent(query: str) -> str:
    """
    Detect query intent to route to appropriate handler.
    
    Returns:
        'summarize' | 'extract' | 'rag' (default)
    """
    query_lower = query.lower()
    
    # Summarization intent
    summarize_keywords = [
        'summarize', 'summary', 'résumé', 'résumer',
        'overview', 'what is this about', 'give me an overview',
        'what does this document say', 'tldr', 'tl;dr'
    ]
    for kw in summarize_keywords:
        if kw in query_lower:
            return 'summarize'
    
    # Extraction intent
    extract_keywords = [
        'extract', 'list all', 'find all', 'find every',
        'what are all the', 'give me all', 'enumerate',
        'extraire', 'lister tous', 'trouver tous'
    ]
    for kw in extract_keywords:
        if kw in query_lower:
            return 'extract'
    
    # Default to RAG
    return 'rag'


if __name__ == "__main__":
    # Test document loading
    import sys
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        chunks, meta = load_and_chunk_document(file_path)
        print(f"Loaded: {meta['file_name']}")
        print(f"Size: {meta['file_size']} bytes")
        print(f"Characters: {meta['char_count']}")
        print(f"Chunks: {meta['chunk_count']}")
        print(f"---")
        if chunks:
            print(f"First chunk preview ({len(chunks[0])} chars):")
            print(chunks[0][:500] + "..." if len(chunks[0]) > 500 else chunks[0])
        else:
            print("(no chunks produced)")
    else:
        print("Usage: python document_loader.py <file_path>")
