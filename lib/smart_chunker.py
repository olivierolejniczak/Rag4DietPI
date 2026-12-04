"""Smart content-aware chunking"""

import re
import hashlib

# page: matches the "\x0c[PAGE:N]\x0c" markers unstructured_parser.py inserts
# into the text when PAGE_ALIGNED_CHUNKING_ENABLED=true (veille GitHub, tache 4).
_PAGE_MARKER_RE = re.compile(r'\n?\x0c\[PAGE:(\d+)\]\x0c\n?')


def smart_chunk_paginated(text, chunk_size=500, chunk_overlap=80, min_chunk_size=100, max_chunk_size=1200):
    """Page-aligned variant of smart_chunk(): splits on the page markers
    first, then runs smart_chunk() independently on each page's text, so no
    chunk ever spans a page boundary and every chunk carries a page_number.

    Falls back to plain smart_chunk() (page_number left unset) when the text
    has no page markers - e.g. .txt/.docx sources with no page concept, or
    when PAGE_ALIGNED_CHUNKING_ENABLED was off during parsing.
    """
    parts = _PAGE_MARKER_RE.split(text)
    if len(parts) == 1:
        return smart_chunk(text, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size)

    # re.split() with one capturing group returns [pre, page_num, page_text, page_num, page_text, ...]
    chunks = []
    pre = parts[0]
    if pre.strip():
        for c in smart_chunk(pre, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size):
            c["page_number"] = None
            chunks.append(c)

    for i in range(1, len(parts), 2):
        page_number = int(parts[i])
        page_text = parts[i + 1] if i + 1 < len(parts) else ""
        for c in smart_chunk(page_text, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size):
            c["page_number"] = page_number
            chunks.append(c)

    return chunks


def smart_chunk(text, chunk_size=500, chunk_overlap=80, min_chunk_size=100, max_chunk_size=1200):
    """Split text into semantic chunks
    
    Args:
        text: Input text to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        min_chunk_size: Minimum chunk size
        max_chunk_size: Maximum chunk size
    
    Returns:
        list: List of chunk dictionaries with text and metadata
    """
    if not text or not text.strip():
        return []
    
    # Guard against pathological config that could stall the force-split loops
    # below (each iteration subtracts chunk_overlap from the split point).
    chunk_overlap = max(0, min(chunk_overlap, chunk_size - 1))

    # Clean text
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    
    chunks = []
    
    # Detect content type for specialized handling
    if _is_table_content(text):
        return _chunk_table(text, max_chunk_size)
    
    if _is_code_content(text):
        return _chunk_code(text, chunk_size, max_chunk_size)
    
    # Standard semantic chunking
    # Split on semantic boundaries
    sections = re.split(r'(?=\n##?\s)', text)

    # Pack consecutive small/medium sections together (up to chunk_size) instead
    # of discarding any section below min_chunk_size. Dropping small sections
    # silently lost short, heading-heavy documents (e.g. DOCX/PPTX made of many
    # brief title+paragraph blocks): every section fell under min_chunk_size, so
    # the file produced zero chunks and was reported as "empty".
    # chunk_size is the packing TARGET; max_chunk_size is the hard cap. flush()
    # emits accumulated "pending" content and force-splits anything above the
    # cap, so no emitted section chunk exceeds max_chunk_size — even if pending
    # grew past it or chunk_size is misconfigured >= max_chunk_size.
    def flush(buf):
        # _make_chunk() already strips the emitted text, so we don't trim buf
        # here — that would drop meaningful separators between packed sections.
        if not buf.strip():
            return
        # Split target must be <= the cap (chunk_size may be misconfigured above
        # max_chunk_size); clamp the point so every emitted piece is <= the cap.
        cap = max(1, min(chunk_size, max_chunk_size))
        while len(buf) > max_chunk_size:
            split_point = min(_find_split_point(buf, cap), max_chunk_size)
            if split_point < 1:
                split_point = max_chunk_size
            chunks.append(_make_chunk(buf[:split_point], "section"))
            buf = buf[max(split_point - chunk_overlap, 1):]
        if buf.strip():
            chunks.append(_make_chunk(buf, "section"))

    pending = ""

    for section in sections:
        if not section.strip():
            continue

        if len(section) <= max_chunk_size:
            if pending and len(pending) + len(section) + 2 > chunk_size:
                flush(pending)
                pending = section
            else:
                pending = (pending + "\n\n" + section) if pending else section
            continue

        # Large section: flush what we accumulated, then split it on paragraphs.
        flush(pending)
        pending = ""

        # Split large sections on paragraphs
        paragraphs = re.split(r'\n\n+', section)
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Check if adding paragraph exceeds target
            if len(current_chunk) + len(para) + 2 > chunk_size and current_chunk:
                if len(current_chunk) >= min_chunk_size:
                    chunks.append(_make_chunk(current_chunk, "paragraph"))
                # Start new chunk with overlap
                overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else ""
                current_chunk = overlap_text + " " + para if overlap_text else para
            else:
                current_chunk = current_chunk + "\n\n" + para if current_chunk else para

            # Force split if exceeds max
            while len(current_chunk) > max_chunk_size:
                split_point = _find_split_point(current_chunk, chunk_size)
                chunks.append(_make_chunk(current_chunk[:split_point], "forced"))
                # Always advance by at least one char so the loop can't stall.
                current_chunk = current_chunk[max(split_point - chunk_overlap, 1):]

        # Carry the paragraph remainder forward so it can merge with the next
        # section instead of being dropped for being under min_chunk_size.
        if current_chunk.strip():
            pending = current_chunk.strip()

    # Always flush the final accumulated content (force-split if over the cap) —
    # never drop it on the min_chunk_size rule (that erased short DOCX/PPTX).
    flush(pending)

    return chunks

def _is_table_content(text):
    """Detect if text is primarily tabular"""
    lines = text.split('\n')
    pipe_lines = sum(1 for l in lines if '|' in l and l.count('|') >= 2)
    return pipe_lines > len(lines) * 0.3

def _is_code_content(text):
    """Detect if text is primarily code"""
    code_indicators = [
        r'^\s*(def |class |function |import |from |#include)',
        r'^\s*\{|\};\s*$',
        r'^\s*(if|for|while|return)\s*[\(\{]',
    ]
    lines = text.split('\n')
    code_lines = sum(1 for l in lines if any(re.match(p, l) for p in code_indicators))
    return code_lines > len(lines) * 0.2

def _chunk_table(text, max_size):
    """Chunk tabular content preserving structure"""
    chunks = []
    lines = text.split('\n')
    current = []
    header = []
    
    for line in lines:
        if '|' in line and not header:
            header = [line]
            if len(lines) > 1 and re.match(r'^[\|\-\s]+$', lines[1] if len(lines) > 1 else ""):
                header.append(lines[1])
        
        current.append(line)
        
        if len('\n'.join(current)) > max_size:
            chunk_text = '\n'.join(current[:-1])
            if chunk_text.strip():
                chunks.append(_make_chunk(chunk_text, "table"))
            current = header + [line]
    
    if current:
        chunk_text = '\n'.join(current)
        if chunk_text.strip():
            chunks.append(_make_chunk(chunk_text, "table"))
    
    return chunks

def _chunk_code(text, target_size, max_size):
    """Chunk code preserving logical blocks"""
    chunks = []
    
    # Split on function/class definitions
    blocks = re.split(r'(?=\n(?:def |class |function ))', text)
    
    current = ""
    for block in blocks:
        if len(current) + len(block) > target_size and current:
            chunks.append(_make_chunk(current, "code"))
            current = block
        else:
            current = current + block if current else block
        
        while len(current) > max_size:
            split_point = current.rfind('\n', 0, target_size)
            if split_point <= 0:
                split_point = target_size
            chunks.append(_make_chunk(current[:split_point], "code"))
            current = current[split_point:]
    
    if current.strip():
        chunks.append(_make_chunk(current, "code"))
    
    return chunks

def _find_split_point(text, target):
    """Find optimal split point near target"""
    # Prefer sentence boundaries
    for sep in ['. ', '.\n', '? ', '! ', '\n\n', '\n', ' ']:
        pos = text.rfind(sep, 0, target + 50)
        if pos > target * 0.7:
            return pos + len(sep)
    return target

def _make_chunk(text, chunk_type):
    """Create chunk dictionary with metadata"""
    text = text.strip()
    return {
        "text": text,
        "type": chunk_type,
        "char_count": len(text),
        "hash": hashlib.md5(text.encode()).hexdigest()[:12],
    }
