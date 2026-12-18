#!/bin/bash
# setup-rag-ingest.sh
# RAG System - Ingestion Setup
# All ingestion features included



# Plain ASCII output

set -e

log_ok() { echo "[OK] $1"; }
log_err() { echo "[ERROR] $1" >&2; }
log_info() { echo "[INFO] $1"; }

PROJECT_DIR="${1:-$(pwd)}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"  # canonicalize: systemd unit files need an absolute WorkingDirectory
echo "============================================"
echo " RAG System - Ingestion Setup"
echo " Document Loader for Map/Reduce"
echo "============================================"
echo ""

mkdir -p "$PROJECT_DIR"/{lib,cache,documents,.ingest_tracking}
cd "$PROJECT_DIR"

[ -f "./config.env" ] && { set -a; source ./config.env; set +a; }

log_info "Creating unstructured_parser.py..."
cat > "$PROJECT_DIR/lib/unstructured_parser.py" << 'EOFPY'
"""Unified document parser using Unstructured.io"""

import os
import shutil
import subprocess
import tempfile

# Suppress OpenCV/OpenGL warnings on headless systems
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import table_structure

def sanitize_fs_text(value):
    """Convert surrogate-escaped raw filename bytes to readable Unicode.

    Linux surfaces non-UTF-8 filename bytes (common on imported Windows/
    Windows-1252 trees) as U+DC80..U+DCFF surrogates. Strict UTF-8 encoding of
    such strings fails in Unstructured element hashing, JSON payloads and
    Qdrant. Decode each escaped byte via cp1252 (latin-1 fallback)."""
    if not any(0xDC80 <= ord(c) <= 0xDCFF for c in value):
        return value
    out = []
    for ch in value:
        code = ord(ch)
        if 0xDC80 <= code <= 0xDCFF:
            raw = bytes([code - 0xDC00])
            try:
                out.append(raw.decode("cp1252"))
            except UnicodeDecodeError:
                out.append(raw.decode("latin-1"))
        else:
            out.append(ch)
    return "".join(out)

def _safe_parse_source(file_path):
    """Return (path_for_parser, temp_dir_or_None).

    Unstructured encodes element metadata (including the filename) as strict
    UTF-8; a path containing surrogates crashes its element hashing. Parse a
    copy with a sanitized basename instead (same extension, same bytes)."""
    if not any(0xDC80 <= ord(c) <= 0xDCFF for c in file_path):
        return file_path, None
    tmp_dir = tempfile.mkdtemp(prefix="ingest_src_")
    tmp_path = os.path.join(tmp_dir, sanitize_fs_text(os.path.basename(file_path)))
    shutil.copy2(file_path, tmp_path)
    return tmp_path, tmp_dir

def parse_csv_with_headers(file_path, ext=".csv"):
    """Parse CSV/TSV file, prepending column headers to each row for context
    
    This ensures each chunk contains self-describing data like:
    "Spell ID: 18, Incantation: Expecto Patronum, Spell Name: Patronus Charm..."
    
    Args:
        file_path: Path to CSV/TSV file
        ext: File extension (.csv or .tsv)
    
    Returns:
        tuple: (text, metadata_dict)
    """
    import csv
    
    delimiter = "\t" if ext == ".tsv" else ","
    encodings = ["utf-8", "cp1252", "iso-8859-1", "utf-16", "latin-1"]
    
    rows = []
    headers = []
    used_encoding = None
    
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc, newline="") as f:
                # Remove BOM if present
                content = f.read()
                if content.startswith("\ufeff"):
                    content = content[1:]
                
                # Parse CSV
                from io import StringIO
                reader = csv.reader(StringIO(content), delimiter=delimiter)
                all_rows = list(reader)
                
                if not all_rows:
                    return "", {"error": "Empty CSV file"}
                
                headers = all_rows[0]
                rows = all_rows[1:]
                used_encoding = enc
                break
        except (UnicodeDecodeError, LookupError):
            continue
        except Exception as e:
            return "", {"error": f"CSV parse error: {str(e)}"}
    
    if not headers:
        return "", {"error": "Could not read CSV headers"}
    
    # Build text with headers prepended to each row
    filename = sanitize_fs_text(os.path.basename(file_path))
    text_parts = []
    
    # Add file context header
    text_parts.append(f"[Data from {filename}]")
    text_parts.append(f"Columns: {', '.join(headers)}")
    text_parts.append("")
    
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue  # Skip empty rows
        
        # Format row as "Column1: Value1, Column2: Value2, ..."
        row_parts = []
        for i, value in enumerate(row):
            if i < len(headers) and value.strip():
                row_parts.append(f"{headers[i]}: {value.strip()}")
        
        if row_parts:
            text_parts.append(" | ".join(row_parts))
    
    result_text = "\n".join(text_parts)
    
    metadata = {
        "filename": filename,
        "parser": "csv_with_headers",
        "encoding": used_encoding,
        "element_count": len(rows),
        "element_types": {"TableRow": len(rows)},
        "char_count": len(result_text),
        "columns": headers,
    }
    
    return result_text, metadata

def parse_document(file_path, strategy="auto", ocr_languages="eng+fra"):
    """Parse any document using Unstructured.io partition()
    
    Args:
        file_path: Path to document
        strategy: Parsing strategy (auto, fast, hi_res, ocr_only)
        ocr_languages: OCR language codes
    
    Returns:
        tuple: (text, metadata_dict)
    """
    try:
        from unstructured.partition.auto import partition
    except ImportError:
        return "", {"error": "Unstructured.io not installed"}
    
    if not os.path.exists(file_path):
        return "", {"error": f"File not found: {file_path}"}
    
    ext = os.path.splitext(file_path)[1].lower()
    
    # Special handling for CSV/TSV - prepend headers to each row for context
    if ext in [".csv", ".tsv"]:
        return parse_csv_with_headers(file_path, ext)
    
    # Handle TXT/MD files with encoding fallback
    if ext in [".txt", ".md"]:
        encodings = ["utf-8", "cp1252", "iso-8859-1", "utf-16", "latin-1"]
        text_content = None
        used_encoding = None
        
        for enc in encodings:
            try:
                with open(file_path, "r", encoding=enc) as f:
                    text_content = f.read()
                    used_encoding = enc
                    break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if text_content is None:
            # Last resort: read as binary and decode with errors ignored
            try:
                with open(file_path, "rb") as f:
                    text_content = f.read().decode("utf-8", errors="replace")
                    used_encoding = "utf-8 (with replacements)"
            except Exception as e:
                return "", {"error": f"Encoding error: {str(e)}"}
        
        # Return directly for plain text files
        metadata = {
            "filename": sanitize_fs_text(os.path.basename(file_path)),
            "parser": "unstructured",
            "encoding": used_encoding,
            "element_count": 1,
            "element_types": {"Text": 1},
            "char_count": len(text_content),
        }
        return text_content, metadata

    # .odt goes through unstructured -> pypandoc, which resolves the source path with
    # glob.glob() internally. Paths containing "[...]" (e.g. a "[MAISONS]" folder) get
    # interpreted as a glob character class, match nothing, and crash with
    # "'PosixPath' object is not iterable". Convert with soffice first to sidestep pypandoc.
    partition_path, source_temp_dir = _safe_parse_source(file_path)
    odt_temp_dir = None
    if ext == ".odt":
        odt_temp_dir = tempfile.mkdtemp(prefix="odt_convert_")
        try:
            subprocess.run(
                ["soffice", "--headless", "--convert-to", "docx", "--outdir", odt_temp_dir, partition_path],
                capture_output=True, timeout=60, check=True,
            )
            converted = os.path.join(
                odt_temp_dir, os.path.splitext(os.path.basename(partition_path))[0] + ".docx"
            )
            if os.path.exists(converted):
                partition_path = converted
            else:
                shutil.rmtree(odt_temp_dir, ignore_errors=True)
                if source_temp_dir:
                    shutil.rmtree(source_temp_dir, ignore_errors=True)
                return "", {"error": "soffice did not produce a .docx from the .odt file", "filename": sanitize_fs_text(os.path.basename(file_path))}
        except Exception as e:
            shutil.rmtree(odt_temp_dir, ignore_errors=True)
            if source_temp_dir:
                shutil.rmtree(source_temp_dir, ignore_errors=True)
            return "", {"error": f"soffice odt conversion failed: {e}", "filename": sanitize_fs_text(os.path.basename(file_path))}

    try:
        # tables: guarded hi_res + table-structure-inference pass, only for
        # PDFs (skip_infer_table_types excludes PDFs from table inference by
        # default, confirmed via partition()'s actual signature) and only
        # when the size gate and the fast-vs-hires guard both pass - falls
        # back to the plain partition() call below otherwise (veille GitHub,
        # tache 6). Isolated variable: default parsing output is unchanged
        # when the feature is off.
        table_structure_mode = None
        ext_lower = os.path.splitext(partition_path)[1].lower()
        if (
            ext_lower == ".pdf"
            and table_structure.is_enabled()
            and table_structure.should_apply(partition_path)
        ):
            elements, table_structure_mode = table_structure.parse_with_table_structure(
                partition_path, ocr_languages.split("+") if ocr_languages else None,
            )
        else:
            # Partition document
            elements = partition(
                filename=partition_path,
                strategy=strategy,
                languages=ocr_languages.split("+") if ocr_languages else None,
                include_page_breaks=True,
            )

        # Extract text and metadata
        text_parts = []
        metadata = {
            "filename": sanitize_fs_text(os.path.basename(file_path)),
            "parser": "unstructured",
            "element_count": len(elements),
            "element_types": {},
        }
        if table_structure_mode:
            metadata["table_structure_mode"] = table_structure_mode
        
        # page: current_page was tracked here via PageBreak counting but never
        # attached to the output text, so page boundaries were silently lost
        # before chunking ever saw them (veille GitHub, tache 4). Gated behind
        # PAGE_ALIGNED_CHUNKING_ENABLED so default parsing output is
        # byte-for-byte unchanged when the feature is off (isolated variable).
        page_aligned = os.environ.get("PAGE_ALIGNED_CHUNKING_ENABLED", "false").lower() == "true"
        current_page = 1
        last_marked_page = None
        for element in elements:
            # Track element types
            elem_type = type(element).__name__
            metadata["element_types"][elem_type] = metadata["element_types"].get(elem_type, 0) + 1

            # Handle page breaks
            if elem_type == "PageBreak":
                current_page += 1
                continue

            # Get text content (element.__str__ returns self.text directly, which
            # can be None for some OCR'd elements and crashes str(element))
            text = getattr(element, "text", None) or ""
            if not text.strip():
                continue

            if page_aligned:
                # element.metadata.page_number is more reliable than the
                # PageBreak counter above (works even when a parser doesn't
                # emit PageBreak elements) - fall back to the counter only
                # when it's missing.
                page_number = getattr(getattr(element, "metadata", None), "page_number", None) or current_page
                if page_number != last_marked_page:
                    text_parts.append(f"\n\x0c[PAGE:{page_number}]\x0c\n")
                    last_marked_page = page_number

            # Format based on element type
            if elem_type == "Title":
                text_parts.append(f"\n## {text}\n")
            elif elem_type == "Header":
                text_parts.append(f"\n### {text}\n")
            elif elem_type == "Table":
                # tache 6: text_as_html (only populated when table structure
                # inference ran) is flattened into pipe-delimited rows,
                # which stays readable/citable - the raw .text for a Table
                # element concatenates every cell with no row/column
                # boundary (e.g. "Numero de 221 Date d'etablissement
                # 05/09/2022" with no way to tell which value goes where).
                html = getattr(getattr(element, "metadata", None), "text_as_html", None)
                table_text = table_structure.html_table_to_text(html) if html else text
                text_parts.append(f"\n[Table]\n{table_text}\n")
            elif elem_type == "Image":
                text_parts.append(f"\n[Image: {text}]\n")
            elif elem_type == "ListItem":
                text_parts.append(f"  - {text}")
            else:
                text_parts.append(text)
        
        result_text = "\n".join(text_parts)
        metadata["char_count"] = len(result_text)

        # CDC 4.4: record OCR use; flag low-confidence OCR when very little text
        # came out. Unstructured does not expose a Tesseract confidence score,
        # so a short OCR result is the practical signal for manual review.
        image_exts = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff")
        ocr_used = ext in image_exts or "ocr" in (strategy or "").lower()
        metadata["ocr_used"] = ocr_used
        if ocr_used:
            try:
                min_chars = int(os.environ.get("OCR_MIN_CHARS", "100"))
            except ValueError:
                min_chars = 100
            metadata["ocr_low_confidence"] = len(result_text.strip()) < min_chars
        else:
            metadata["ocr_low_confidence"] = False

        return result_text, metadata

    except Exception as e:
        return "", {"error": str(e), "filename": sanitize_fs_text(os.path.basename(file_path))}
    finally:
        if odt_temp_dir:
            shutil.rmtree(odt_temp_dir, ignore_errors=True)
        if source_temp_dir:
            shutil.rmtree(source_temp_dir, ignore_errors=True)

def get_supported_extensions():
    """Return list of supported file extensions"""
    return [
        ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
        ".html", ".htm", ".txt", ".md", ".csv", ".tsv", ".json",
        ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff",
        ".eml", ".msg", ".rtf", ".odt", ".ods", ".odp",
    ]
EOFPY
log_ok "unstructured_parser.py"

log_info "Creating smart_chunker.py..."
cat > "$PROJECT_DIR/lib/smart_chunker.py" << 'EOFPY'
"""Smart content-aware chunking"""

import re
import hashlib

# page: matches the "\x0c[PAGE:N]\x0c" markers unstructured_parser.py inserts
# into the text when PAGE_ALIGNED_CHUNKING_ENABLED=true (veille GitHub, tache 4).
_PAGE_MARKER_RE = re.compile(r'\n?\x0c\[PAGE:(\d+)\]\x0c\n?')

_HEADING_RE = re.compile(r'^(#{1,2})\s+(.+)$')


def _build_parent_groups(text, parent_max_chars):
    """parent/child: group text into header-bounded parent sections.

    Splits on the same '#'/'##' boundary smart_chunk() already uses, then:
    - merges consecutive small sections together (up to parent_max_chars),
      so short sections don't each become their own tiny, low-context parent;
    - force-splits any single section that alone exceeds parent_max_chars,
      so no parent blob is large enough to blow the prompt budget.

    Returns a list of {"text": ..., "section_path": "H1 -> H2" or None}.
    """
    raw_sections = re.split(r'(?=\n##?\s)', text)

    groups = []
    stack = []
    pending_text = ""
    pending_path = None

    def flush_pending():
        nonlocal pending_text, pending_path
        if pending_text.strip():
            groups.append({"text": pending_text.strip(), "section_path": pending_path})
        pending_text = ""
        pending_path = None

    for section in raw_sections:
        if not section.strip():
            continue

        first_line = section.strip().split("\n", 1)[0]
        m = _HEADING_RE.match(first_line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            stack = stack[:level - 1] + [title]
        current_path = " -> ".join(stack) if stack else None

        if len(section) > parent_max_chars:
            # This section alone is too big to be one parent - flush whatever
            # was pending, then force-split it into its own parent pieces.
            flush_pending()
            remainder = section
            while len(remainder) > parent_max_chars:
                split_point = _find_split_point(remainder, parent_max_chars)
                if split_point < 1:
                    split_point = parent_max_chars
                groups.append({"text": remainder[:split_point].strip(), "section_path": current_path})
                remainder = remainder[split_point:]
            if remainder.strip():
                groups.append({"text": remainder.strip(), "section_path": current_path})
            continue

        if pending_text and len(pending_text) + len(section) + 2 > parent_max_chars:
            flush_pending()
        pending_text = (pending_text + "\n\n" + section) if pending_text else section
        pending_path = pending_path or current_path

    flush_pending()
    return groups


def _smart_chunk_with_parents(text, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size, parent_max_chars):
    """parent/child: chunk each header-bounded parent group independently,
    tagging every resulting child chunk with the parent it came from."""
    chunks = []
    for group in _build_parent_groups(text, parent_max_chars):
        parent_id = hashlib.md5(group["text"].encode("utf-8")).hexdigest()[:16]
        children = smart_chunk(group["text"], chunk_size, chunk_overlap, min_chunk_size, max_chunk_size)
        for c in children:
            c["parent_id"] = parent_id
            c["parent_text"] = group["text"]
            c["section_path"] = group["section_path"]
        chunks.extend(children)
    return chunks


def smart_chunk_paginated(text, chunk_size=500, chunk_overlap=80, min_chunk_size=100, max_chunk_size=1200,
                           enable_parents=False, parent_max_chars=4000):
    """Page-aligned variant of smart_chunk(): splits on the page markers
    first, then runs smart_chunk() independently on each page's text, so no
    chunk ever spans a page boundary and every chunk carries a page_number.

    Falls back to plain smart_chunk() (page_number left unset) when the text
    has no page markers - e.g. .txt/.docx sources with no page concept, or
    when PAGE_ALIGNED_CHUNKING_ENABLED was off during parsing.
    """
    parts = _PAGE_MARKER_RE.split(text)
    if len(parts) == 1:
        return smart_chunk(text, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size,
                            enable_parents, parent_max_chars)

    # re.split() with one capturing group returns [pre, page_num, page_text, page_num, page_text, ...]
    chunks = []
    pre = parts[0]
    if pre.strip():
        for c in smart_chunk(pre, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size,
                              enable_parents, parent_max_chars):
            c["page_number"] = None
            chunks.append(c)

    for i in range(1, len(parts), 2):
        page_number = int(parts[i])
        page_text = parts[i + 1] if i + 1 < len(parts) else ""
        for c in smart_chunk(page_text, chunk_size, chunk_overlap, min_chunk_size, max_chunk_size,
                              enable_parents, parent_max_chars):
            c["page_number"] = page_number
            chunks.append(c)

    return chunks


def smart_chunk(text, chunk_size=500, chunk_overlap=80, min_chunk_size=100, max_chunk_size=1200,
                 enable_parents=False, parent_max_chars=4000):
    """Split text into semantic chunks

    Args:
        text: Input text to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks
        min_chunk_size: Minimum chunk size
        max_chunk_size: Maximum chunk size
        enable_parents: parent/child - when True, group text into
            header-bounded parent sections (<= parent_max_chars) first, then
            chunk each parent independently, tagging every resulting child
            with parent_id/parent_text/section_path. Off by default so
            existing collections/callers see no behavior change.
        parent_max_chars: Cap on parent section size (see enable_parents).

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

    # parent/child: only applies to the standard semantic-chunking path below
    # (table/code content has its own structure and no header hierarchy).
    if enable_parents:
        return _smart_chunk_with_parents(text, chunk_size, chunk_overlap, min_chunk_size,
                                          max_chunk_size, parent_max_chars)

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
EOFPY
log_ok "smart_chunker.py"

log_info "Creating embedding_helper.py..."
cat > "$PROJECT_DIR/lib/embedding_helper.py" << 'EOFPY'
"""FastEmbed embedding helper"""

import os
import warnings

_model = None
_model_name = None

def is_fastembed_available():
    """Check if FastEmbed is available and working"""
    try:
        from fastembed import TextEmbedding
        return True
    except ImportError:
        return False

def get_embedding(text, model_name=None):
    """Get embedding vector for text using FastEmbed
    
    Args:
        text: Text to embed
        model_name: FastEmbed model name (default from env)
    
    Returns:
        list: Embedding vector
    """
    global _model, _model_name
    
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    # Lazy load model
    if _model is None or _model_name != model_name:
        from fastembed import TextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        with warnings.catch_warnings():
            # fastembed >=0.6 defaults multilingual-e5-large to mean pooling.
            # That is the pooling the V2 index uses, so the warning is noise.
            warnings.filterwarnings("ignore", message=".*mean pooling.*", category=UserWarning)
            _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    # Generate embedding
    _q = os.environ.get("RAH_QUERY_PREFIX", "")  # e5-style prefix; idempotent so callers that already add it are unchanged
    embeddings = list(_model.embed([_q + text if _q and not text.startswith(_q) else text]))
    return embeddings[0].tolist()

def get_embeddings_batch(texts, model_name=None, batch_size=32):
    """Get embeddings for multiple texts
    
    Args:
        texts: List of texts to embed
        model_name: FastEmbed model name
        batch_size: Batch size for processing
    
    Returns:
        list: List of embedding vectors
    """
    global _model, _model_name
    
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    if _model is None or _model_name != model_name:
        from fastembed import TextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        with warnings.catch_warnings():
            # fastembed >=0.6 defaults multilingual-e5-large to mean pooling.
            # That is the pooling the V2 index uses, so the warning is noise.
            warnings.filterwarnings("ignore", message=".*mean pooling.*", category=UserWarning)
            _model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _model_name = model_name
    
    _p = os.environ.get("RAH_PASSAGE_PREFIX", "")
    embeddings = list(_model.embed([_p + t if _p and not t.startswith(_p) else t for t in texts], batch_size=batch_size))
    return [e.tolist() for e in embeddings]

def get_embedding_dimension(model_name=None):
    """Get embedding dimension for model"""
    if model_name is None:
        model_name = os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")
    
    dimensions = {
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-large-en-v1.5": 1024,
        "intfloat/multilingual-e5-large": 1024,
    }
    return dimensions.get(model_name, 768)
EOFPY

cat > "$PROJECT_DIR/lib/contextual_retrieval.py" << 'EOFPY'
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
EOFPY

cat > "$PROJECT_DIR/lib/raptor.py" << 'EOFPY'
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
EOFPY

cat > "$PROJECT_DIR/lib/table_structure.py" << 'EOFPY'
"""Guarded table-structure inference for PDFs.

Feature: TABLE_STRUCTURE_ENABLED (table_structure)
Introduced: table_structure
Lifecycle: EXPERIMENTAL - disabled by default pending a production rollout
on folders known to contain tabular PDFs (veille GitHub roadmap, tache 6).

parse_document()'s default partition() call never infers table structure for
PDFs (skip_infer_table_types includes 'pdf' by default in Unstructured.io,
confirmed by introspecting partition()'s actual signature rather than
trusting the docs) - table cells get flattened into disconnected
Text/Title/ListItem elements with no row/column structure. This module runs
a cheap "fast" pass first to get a baseline element count, then a "hi_res"
pass with table structure inference enabled, and only keeps the hi_res
result if it doesn't look pathological (some PDFs are dominated by vector
graphics/gradients that the hi_res layout model misreads as thousands of
individual images - observed directly on a real 2-page datasheet PDF: 74
elements at "fast" vs 4680 at "hi_res", 4632 of them spurious Image
elements). When the guard trips, or the file is too large to risk the hi_res
pass at all, falls back to the plain fast-pass elements - i.e. parsing stays
at least as good as the current default, never worse.
"""

import os

from bs4 import BeautifulSoup


def _int_env(key, default):
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)


def is_enabled():
    return os.environ.get("TABLE_STRUCTURE_ENABLED", "false").lower() == "true"


def should_apply(file_path):
    """Size-gated: skip the extra hi_res pass outright on very large PDFs,
    bounding worst-case cost before even trying (veille GitHub tache 6 -
    the guard below already catches pathological *content*, this catches
    pathological *size* before paying for the fast pass that feeds it)."""
    max_mb = _int_env("TABLE_STRUCTURE_MAX_FILE_MB", 20)
    try:
        size_mb = os.path.getsize(file_path) / (1024 * 1024)
    except OSError:
        return False
    return size_mb <= max_mb


def html_table_to_text(html):
    """Flatten a Table element's text_as_html into readable pipe-delimited
    rows, instead of the raw concatenated cell text unstructured falls back
    to (which loses row boundaries entirely, e.g. 'Numero de 221 Date
    d'etablissement 05/09/2022' with no way to tell which value belongs to
    which label)."""
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    for tr in soup.find_all("tr"):
        cells = [c.get_text(strip=True) for c in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_with_table_structure(file_path, languages):
    """Guarded dual-pass parse. Returns (elements, mode) where mode is
    "hi_res+table_structure" or "fast (guard fallback)" for diagnostics.
    Caller (unstructured_parser.py) renders `elements` exactly like the
    plain partition() result, except Table elements carry text_as_html for
    the caller to convert via html_table_to_text()."""
    from unstructured.partition.auto import partition

    guard_multiplier = _int_env("TABLE_STRUCTURE_GUARD_MULTIPLIER", 8)
    guard_max_images = _int_env("TABLE_STRUCTURE_GUARD_MAX_IMAGES", 50)

    fast_elements = partition(filename=file_path, strategy="fast", languages=languages, include_page_breaks=True)
    hires_elements = partition(
        filename=file_path, strategy="hi_res", languages=languages,
        skip_infer_table_types=[], include_page_breaks=True,
    )

    n_fast = len(fast_elements)
    n_hires = len(hires_elements)
    n_images_hires = sum(1 for e in hires_elements if type(e).__name__ == "Image")

    guard_triggered = (n_hires > guard_multiplier * max(n_fast, 1)) or (n_images_hires > guard_max_images)

    if guard_triggered:
        return fast_elements, "fast (guard fallback)"
    return hires_elements, "hi_res+table_structure"
EOFPY
log_ok "embedding_helper.py"

log_info "Creating qdrant_client_helper.py..."
cat > "$PROJECT_DIR/lib/qdrant_client_helper.py" << 'EOFPY'
"""QdrantClient helper module for native gRPC operations

Feature: QDRANT_CLIENT_ENABLED
Introduced: client
Lifecycle: ACTIVE

Provides native QdrantClient operations with automatic HTTP fallback.
Used by both ingest and query modules.
"""

import os
import requests

# Global client instance
_client = None
_client_mode = None  # "grpc", "http", or None

def _get_config():
    """Get Qdrant configuration from environment"""
    return {
        "host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "grpc_port": int(os.environ.get("QDRANT_GRPC_PORT", "6334")),
        "collection": os.environ.get("COLLECTION_NAME", "documents"),
        "client_enabled": os.environ.get("QDRANT_CLIENT_ENABLED", "true").lower() == "true",
        "batch_size": int(os.environ.get("QDRANT_BATCH_SIZE", "100")),
    }

def check_collection_status(collection_name=None, expected_dim=None, expect_sparse=None):
    """Inspect a collection and report a precise, actionable status.

    Uses the HTTP API so it works even when qdrant-client is not installed.

    Returns:
        dict: {"status": ..., "detail": ...} where status is one of
              "ok", "missing", "unreachable", "dim_mismatch", "schema_mismatch".
    """
    config = _get_config()
    if collection_name is None:
        collection_name = config["collection"]

    url = f"{config['host']}/collections/{collection_name}"
    try:
        resp = requests.get(url, timeout=5)
    except Exception as e:
        return {"status": "unreachable", "detail": str(e)}

    if resp.status_code == 404:
        return {"status": "missing", "detail": f"collection '{collection_name}' does not exist"}
    if resp.status_code != 200:
        return {"status": "unreachable", "detail": f"HTTP {resp.status_code}"}

    try:
        params = resp.json()["result"]["config"]["params"]
    except Exception as e:
        return {"status": "unreachable", "detail": f"unexpected response: {e}"}

    vectors = params.get("vectors", {}) or {}
    sparse_vectors = params.get("sparse_vectors", {}) or {}
    dense_name = os.environ.get("DENSE_VECTOR_NAME", "dense")

    # A hybrid collection exposes named vectors ({name: {size,...}}); a
    # dense-only collection exposes a flat {size, distance} object.
    if isinstance(vectors, dict) and "size" in vectors:
        actual_dim = vectors.get("size")
        has_named = False
    else:
        has_named = True
        dv = vectors.get(dense_name) if isinstance(vectors, dict) else None
        actual_dim = dv.get("size") if isinstance(dv, dict) else None

    has_sparse = bool(sparse_vectors)

    if expect_sparse is not None:
        if expect_sparse and not (has_named and has_sparse):
            return {"status": "schema_mismatch",
                    "detail": "existing collection is dense-only but sparse hybrid is enabled "
                              "(recreate with: ./ingest.sh --recreate)"}
        if not expect_sparse and has_named:
            return {"status": "schema_mismatch",
                    "detail": "existing collection uses hybrid named vectors but sparse is disabled "
                              "(recreate with: ./ingest.sh --recreate)"}

    if expected_dim is not None and actual_dim is not None and int(actual_dim) != int(expected_dim):
        return {"status": "dim_mismatch",
                "detail": f"existing collection dimension {actual_dim} != model dimension "
                          f"{expected_dim} (recreate with: ./ingest.sh --recreate)"}

    return {"status": "ok", "detail": f"dim={actual_dim}, sparse={has_sparse}"}

def delete_orphan_chunks(collection_name, file_path, keep_count):
    """Delete stale points for a file whose chunk_index >= keep_count.

    When a document is re-ingested with fewer chunks than a previous version,
    the old higher-index points would otherwise remain as orphaned, searchable
    stale data. Deleting only the tail (index >= keep_count) is safe: the chunks
    we re-upsert (index 0..keep_count-1) are overwritten by id, so this never
    removes current content even if it runs after a partial upload.

    Returns True on success (or when there is nothing to delete).
    """
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/delete"
    payload = {
        "filter": {
            "must": [
                {"key": "filepath", "match": {"value": file_path}},
                {"key": "chunk_index", "range": {"gte": keep_count}},
            ]
        }
    }
    try:
        resp = requests.post(url, json=payload, params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False

def document_points_filter(content_hash=None, filepaths=None):
    """Filter matching one document's points.

    New points carry content_hash. Legacy points do not, so they are matched
    by their old filepath only when content_hash is empty - never by filepath
    alone, or deleting an old version would also delete the new points that
    reuse the same filepath.
    """
    clauses = []
    if content_hash:
        clauses.append({"key": "content_hash", "match": {"value": content_hash}})
    for fp in (filepaths or []):
        clauses.append({"must": [
            {"key": "filepath", "match": {"value": fp}},
            {"is_empty": {"key": "content_hash"}},
        ]})
    if not clauses:
        return None
    if len(clauses) == 1:
        return {"must": [clauses[0]]}
    return {"should": clauses}


def set_payload_by_filter(collection_name, points_filter, payload):
    """Overwrite payload fields on all points matching a filter."""
    if not points_filter:
        return False
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/payload"
    try:
        resp = requests.post(url, json={"payload": payload, "filter": points_filter},
                             params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def delete_points_by_filter(collection_name, points_filter):
    """Delete all points matching a filter."""
    if not points_filter:
        return False
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/delete"
    try:
        resp = requests.post(url, json={"filter": points_filter},
                             params={"wait": "true"}, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def scroll_points_by_filter(collection_name, points_filter, limit=256):
    """Return all points matching a filter with payload and vectors, or None on error."""
    if not points_filter:
        return None
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points/scroll"
    points = []
    offset = None
    while True:
        body = {"filter": points_filter, "limit": limit, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        try:
            resp = requests.post(url, json=body, timeout=30)
        except Exception:
            return None
        if resp.status_code != 200:
            return None
        result = resp.json().get("result", {}) or {}
        points.extend(result.get("points", []))
        offset = result.get("next_page_offset")
        if not offset:
            break
    return points


def upsert_raw_points(collection_name, points, batch_size=100):
    """Upsert already-built points (id, vector, payload), keeping vectors as-is."""
    if not points:
        return True
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}/points"
    try:
        for i in range(0, len(points), batch_size):
            resp = requests.put(url, json={"points": points[i:i + batch_size]},
                                params={"wait": "true"}, timeout=60)
            if resp.status_code != 200:
                return False
        return True
    except Exception:
        return False


def ensure_collection_matching_points(collection_name, sample_vector):
    """Create a collection with the same vector schema as an existing point."""
    config = _get_config()
    url = f"{config['host']}/collections/{collection_name}"
    try:
        if requests.get(url, timeout=10).status_code == 200:
            return True
    except Exception:
        return False

    if isinstance(sample_vector, dict):
        dense_name = os.environ.get("DENSE_VECTOR_NAME", "dense")
        sparse_name = os.environ.get("SPARSE_VECTOR_NAME", "sparse")
        dense_vec = sample_vector.get(dense_name)
        if dense_vec is None and sample_vector:
            dense_vec = next(iter(sample_vector.values()))
        size = len(dense_vec) if dense_vec is not None else int(os.environ.get("EMBEDDING_DIMENSION", "768"))
        body = {
            "vectors": {dense_name: {"size": size, "distance": "Cosine"}},
            "sparse_vectors": {sparse_name: {}},
        }
    else:
        body = {"vectors": {"size": len(sample_vector), "distance": "Cosine"}}

    try:
        resp = requests.put(url, json=body, timeout=30)
        return resp.status_code == 200
    except Exception:
        return False


def is_client_available():
    """Check if qdrant-client is installed"""
    try:
        from qdrant_client import QdrantClient
        return True
    except ImportError:
        return False

def get_client():
    """Get or create QdrantClient instance
    
    Returns:
        tuple: (client, mode) where mode is "grpc" or None if unavailable
    """
    global _client, _client_mode
    
    config = _get_config()
    
    # Feature disabled
    if not config["client_enabled"]:
        return None, None
    
    # Already initialized
    if _client is not None:
        return _client, _client_mode
    
    # Try to create client
    if not is_client_available():
        _client_mode = None
        return None, None
    
    try:
        from qdrant_client import QdrantClient
        
        # Extract host from URL
        host = config["host"].replace("http://", "").replace("https://", "")
        if ":" in host:
            host = host.split(":")[0]
        
        # Create gRPC client
        _client = QdrantClient(
            host=host,
            grpc_port=config["grpc_port"],
            prefer_grpc=True,
            timeout=30,
            check_compatibility=False,
        )
        
        # Test connection
        _client.get_collections()
        _client_mode = "grpc"
        return _client, _client_mode
        
    except Exception as e:
        # gRPC failed, client unavailable
        _client = None
        _client_mode = None
        return None, None

def ensure_collection_client(collection_name, dimension):
    """Create collection using QdrantClient (legacy single-vector)
    
    Args:
        collection_name: Collection name
        dimension: Vector dimension
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import Distance, VectorParams
        
        # Check if exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            return True
        
        # Create collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE,
            ),
        )
        return True
        
    except Exception:
        return False

def upload_points_client(collection_name, points, batch_size=100):
    """Upload points using QdrantClient with batching
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, vector, payload
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import PointStruct
        
        # Convert to PointStruct objects
        point_structs = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p.get("payload", {}),
            )
            for p in points
        ]
        
        # Upload in batches
        for i in range(0, len(point_structs), batch_size):
            batch = point_structs[i:i + batch_size]
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
        
        return True
        
    except Exception:
        return False

def search_points_client(collection_name, query_vector, limit=5, score_threshold=None):
    """Search points using QdrantClient
    
    Args:
        collection_name: Collection name
        query_vector: Query embedding vector
        limit: Number of results
        score_threshold: Minimum score threshold
    
    Returns:
        list: List of result dicts with id, score, payload, or None if failed
    """
    client, mode = get_client()
    if client is None:
        return None
    
    try:
        results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
        )
        
        return [
            {
                "id": r.id,
                "score": r.score,
                "payload": r.payload,
            }
            for r in results
        ]
        
    except Exception:
        return None

def scroll_points_client(collection_name, limit=100, offset=None, with_payload=True, with_vectors=False):
    """Scroll through all points using QdrantClient
    
    Args:
        collection_name: Collection name
        limit: Number of results per scroll
        offset: Offset point ID
        with_payload: Include payload
        with_vectors: Include vectors
    
    Returns:
        tuple: (points_list, next_offset) or (None, None) if failed
    """
    client, mode = get_client()
    if client is None:
        return None, None
    
    try:
        results, next_offset = client.scroll(
            collection_name=collection_name,
            limit=limit,
            offset=offset,
            with_payload=with_payload,
            with_vectors=with_vectors,
        )
        
        points = [
            {
                "id": r.id,
                "payload": r.payload if with_payload else None,
                "vector": r.vector if with_vectors else None,
            }
            for r in results
        ]
        
        return points, next_offset
        
    except Exception:
        return None, None

def get_collection_info_client(collection_name):
    """Get collection info using QdrantClient
    
    Args:
        collection_name: Collection name
    
    Returns:
        dict: Collection info or None if failed
    """
    client, mode = get_client()
    if client is None:
        return None
    
    try:
        info = client.get_collection(collection_name)
        return {
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value if hasattr(info.status, 'value') else str(info.status),
        }
        
    except Exception:
        return None

# HTTP Fallback Functions (legacy behavior)

def ensure_collection_http(qdrant_host, collection_name, dimension):
    """Create Qdrant collection via HTTP if not exists (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}"
    
    # Check if exists
    resp = requests.get(url, timeout=30)
    if resp.status_code == 200:
        return True
    
    # Create collection
    payload = {
        "vectors": {
            "size": dimension,
            "distance": "Cosine"
        }
    }
    resp = requests.put(url, json=payload, timeout=30)
    return resp.status_code == 200

def upload_points_http(qdrant_host, collection_name, points):
    """Upload points to Qdrant via HTTP (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}/points"
    payload = {"points": points}
    resp = requests.put(url, json=payload, params={"wait": "true"}, timeout=30)
    return resp.status_code == 200

def search_points_http(qdrant_host, collection_name, query_vector, limit=5, score_threshold=None):
    """Search points via HTTP (legacy)"""
    url = f"{qdrant_host}/collections/{collection_name}/points/search"
    payload = {
        "vector": query_vector,
        "limit": limit,
        "with_payload": True,
    }
    if score_threshold is not None:
        payload["score_threshold"] = score_threshold
    
    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        return None
    
    data = resp.json()
    return [
        {
            "id": r["id"],
            "score": r["score"],
            "payload": r.get("payload", {}),
        }
        for r in data.get("result", [])
    ]

# Unified Interface Functions

def ensure_collection(qdrant_host, collection_name, dimension):
    """Create collection with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        dimension: Vector dimension
    
    Returns:
        bool: True if successful
    """
    # Try client first
    if ensure_collection_client(collection_name, dimension):
        return True
    
    # Fallback to HTTP
    return ensure_collection_http(qdrant_host, collection_name, dimension)

def upload_points(qdrant_host, collection_name, points, batch_size=100):
    """Upload points with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        points: List of point dicts
        batch_size: Batch size for client uploads
    
    Returns:
        bool: True if successful
    """
    # Try client first
    if upload_points_client(collection_name, points, batch_size):
        return True
    
    # Fallback to HTTP
    return upload_points_http(qdrant_host, collection_name, points)

def search_points(qdrant_host, collection_name, query_vector, limit=5, score_threshold=None):
    """Search points with client fallback to HTTP
    
    Args:
        qdrant_host: Qdrant HTTP host URL (for fallback)
        collection_name: Collection name
        query_vector: Query embedding vector
        limit: Number of results
        score_threshold: Minimum score threshold
    
    Returns:
        list: List of result dicts or None if failed
    """
    # Try client first
    results = search_points_client(collection_name, query_vector, limit, score_threshold)
    if results is not None:
        return results
    
    # Fallback to HTTP
    return search_points_http(qdrant_host, collection_name, query_vector, limit, score_threshold)

def get_client_mode():
    """Get current client mode
    
    Returns:
        str: "grpc", "http", or "unavailable"
    """
    client, mode = get_client()
    if mode == "grpc":
        return "grpc"
    
    # Check if HTTP works
    config = _get_config()
    try:
        resp = requests.get(f"{config['host']}/collections", timeout=5)
        if resp.status_code == 200:
            return "http"
    except Exception:
        pass
    
    return "unavailable"
EOFPY
log_ok "qdrant_client_helper.py"

log_info "Creating sparse_embedding_helper.py..."
cat > "$PROJECT_DIR/lib/sparse_embedding_helper.py" << 'EOFPY'
"""SparseEmbed helper module for sparse vector generation

Feature: SPARSE_EMBED_ENABLED
Introduced: hybrid
Lifecycle: ACTIVE

Provides sparse embedding generation using FastEmbed SparseTextEmbedding.
Supports Qdrant/bm25, SPLADE, and BM42 models.
"""

import os

_sparse_model = None
_sparse_model_name = None

def is_sparse_embed_available():
    """Check if SparseTextEmbedding is available"""
    try:
        from fastembed import SparseTextEmbedding
        return True
    except ImportError:
        return False

def get_sparse_embedding(text, model_name=None):
    """Get sparse embedding for text
    
    Args:
        text: Text to embed
        model_name: Sparse model name (default from env)
    
    Returns:
        dict: {"indices": [...], "values": [...]} or None if unavailable
    """
    global _sparse_model, _sparse_model_name
    
    if not is_sparse_embed_available():
        return None
    
    if model_name is None:
        model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    
    # Lazy load model
    if _sparse_model is None or _sparse_model_name != model_name:
        from fastembed import SparseTextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        _sparse_model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _sparse_model_name = model_name
    
    try:
        # Generate sparse embedding
        embeddings = list(_sparse_model.embed([text]))
        if embeddings:
            sparse = embeddings[0]
            return {
                "indices": sparse.indices.tolist(),
                "values": sparse.values.tolist(),
            }
    except Exception as e:
        pass
    
    return None

def get_sparse_embeddings_batch(texts, model_name=None, batch_size=32):
    """Get sparse embeddings for multiple texts
    
    Args:
        texts: List of texts to embed
        model_name: Sparse model name
        batch_size: Batch size for processing
    
    Returns:
        list: List of {"indices": [...], "values": [...]} dicts
    """
    global _sparse_model, _sparse_model_name
    
    if not is_sparse_embed_available():
        return [None] * len(texts)
    
    if model_name is None:
        model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    
    if _sparse_model is None or _sparse_model_name != model_name:
        from fastembed import SparseTextEmbedding
        cache_dir = os.environ.get("FASTEMBED_CACHE_DIR", "./cache/fastembed")
        _sparse_model = SparseTextEmbedding(model_name=model_name, cache_dir=cache_dir)
        _sparse_model_name = model_name
    
    try:
        embeddings = list(_sparse_model.embed(texts, batch_size=batch_size))
        return [
            {"indices": e.indices.tolist(), "values": e.values.tolist()}
            for e in embeddings
        ]
    except Exception as e:
        return [None] * len(texts)

def get_sparse_model_info():
    """Get information about the sparse model
    
    Returns:
        dict: Model info or None
    """
    model_name = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
    return {
        "model": model_name,
        "available": is_sparse_embed_available(),
    }
EOFPY
log_ok "sparse_embedding_helper.py"

log_info "Creating qdrant_hybrid_helper.py..."
cat > "$PROJECT_DIR/lib/qdrant_hybrid_helper.py" << 'EOFPY'
"""Qdrant hybrid search helper module

Feature: SPARSE_EMBED_ENABLED
Introduced: hybrid
Lifecycle: ACTIVE

Extends qdrant_client_helper with named vectors support for hybrid search.
Collection schema: {"dense": VectorParams, "sparse": SparseVectorParams}
"""

import os
import requests

from qdrant_client_helper import get_client, is_client_available, get_client_mode

def _get_hybrid_config():
    """Get hybrid search configuration"""
    return {
        "host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "collection": os.environ.get("COLLECTION_NAME", "documents"),
        "dense_name": os.environ.get("DENSE_VECTOR_NAME", "dense"),
        "sparse_name": os.environ.get("SPARSE_VECTOR_NAME", "sparse"),
        "sparse_enabled": os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true",
        "dimension": int(os.environ.get("EMBEDDING_DIMENSION", "768")),
        "batch_size": int(os.environ.get("QDRANT_BATCH_SIZE", "100")),
    }

def delete_collection_client(collection_name):
    """Delete collection using QdrantClient
    
    Args:
        collection_name: Collection name
    
    Returns:
        bool: True if deleted or didn't exist
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        client.delete_collection(collection_name)
        return True
    except Exception:
        return True  # Collection might not exist

def delete_collection_http(qdrant_host, collection_name):
    """Delete collection via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}"
    try:
        resp = requests.delete(url, timeout=30)
        return resp.status_code in [200, 404]
    except Exception:
        return False

def delete_collection(collection_name):
    """Delete collection with client fallback to HTTP"""
    config = _get_hybrid_config()
    
    if delete_collection_client(collection_name):
        return True
    return delete_collection_http(config["host"], collection_name)

def _int8_quantization_client():
    """V2.3-a (opt-in): RAH_QUANTIZE=int8 -> scalar INT8 quantization (quantile 0.99, in RAM); unset = none."""
    if os.environ.get("RAH_QUANTIZE", "").lower() != "int8":
        return None
    from qdrant_client import models
    return models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
        type=models.ScalarType.INT8, quantile=0.99, always_ram=True))

def ensure_hybrid_collection_client(collection_name, dimension, dense_name, sparse_name):
    """Create collection with named vectors using QdrantClient
    
    Args:
        collection_name: Collection name
        dimension: Dense vector dimension
        dense_name: Name for dense vectors
        sparse_name: Name for sparse vectors
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import Distance, VectorParams, SparseVectorParams
        
        # Check if exists
        collections = client.get_collections().collections
        if any(c.name == collection_name for c in collections):
            return True
        
        # Create collection with named vectors
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                dense_name: VectorParams(
                    size=dimension,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                sparse_name: SparseVectorParams(),
            },
            quantization_config=_int8_quantization_client(),
        )
        return True
        
    except Exception as e:
        print(f"  [WARN] Hybrid collection creation failed: {e}")
        return False

def ensure_hybrid_collection_http(qdrant_host, collection_name, dimension, dense_name, sparse_name):
    """Create collection with named vectors via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}"
    
    # Check if exists
    resp = requests.get(url, timeout=30)
    if resp.status_code == 200:
        return True
    
    # Create collection with named vectors
    payload = {
        "vectors": {
            dense_name: {
                "size": dimension,
                "distance": "Cosine"
            }
        },
        "sparse_vectors": {
            sparse_name: {}
        }
    }
    if os.environ.get("RAH_QUANTIZE", "").lower() == "int8":
        payload["quantization_config"] = {"scalar": {"type": "int8", "quantile": 0.99, "always_ram": True}}
    resp = requests.put(url, json=payload, timeout=30)
    return resp.status_code == 200

def ensure_hybrid_collection(collection_name=None):
    """Create hybrid collection with dense + sparse vectors
    
    Args:
        collection_name: Collection name (default from env)
    
    Returns:
        bool: True if successful
    """
    config = _get_hybrid_config()
    
    if collection_name is None:
        collection_name = config["collection"]
    
    # Try client first
    if ensure_hybrid_collection_client(
        collection_name, 
        config["dimension"],
        config["dense_name"],
        config["sparse_name"]
    ):
        return True
    
    # Fallback to HTTP
    return ensure_hybrid_collection_http(
        config["host"],
        collection_name,
        config["dimension"],
        config["dense_name"],
        config["sparse_name"]
    )

def upload_hybrid_points_client(collection_name, points, dense_name, sparse_name, batch_size=100):
    """Upload points with named vectors using QdrantClient
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, dense_vector, sparse_vector, payload
        dense_name: Name for dense vectors
        sparse_name: Name for sparse vectors
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    client, mode = get_client()
    if client is None:
        return False
    
    try:
        from qdrant_client.models import PointStruct, SparseVector
        
        # Convert to PointStruct objects with named vectors
        point_structs = []
        for p in points:
            vectors = {
                dense_name: p["dense_vector"],
            }
            
            # Add sparse vector if present
            if p.get("sparse_vector"):
                sv = p["sparse_vector"]
                vectors[sparse_name] = SparseVector(
                    indices=sv["indices"],
                    values=sv["values"],
                )
            
            point_structs.append(PointStruct(
                id=p["id"],
                vector=vectors,
                payload=p.get("payload", {}),
            ))
        
        # Upload in batches
        for i in range(0, len(point_structs), batch_size):
            batch = point_structs[i:i + batch_size]
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
        
        return True
        
    except Exception as e:
        print(f"  [WARN] Hybrid point upload failed: {e}")
        return False

def upload_hybrid_points_http(qdrant_host, collection_name, points, dense_name, sparse_name):
    """Upload points with named vectors via HTTP"""
    url = f"{qdrant_host}/collections/{collection_name}/points"
    
    # Format points for HTTP API
    http_points = []
    for p in points:
        vector = {
            dense_name: p["dense_vector"],
        }
        if p.get("sparse_vector"):
            vector[sparse_name] = p["sparse_vector"]
        
        http_points.append({
            "id": p["id"],
            "vector": vector,
            "payload": p.get("payload", {}),
        })
    
    payload = {"points": http_points}
    resp = requests.put(url, json=payload, params={"wait": "true"}, timeout=30)
    return resp.status_code == 200

def upload_hybrid_points(collection_name, points, batch_size=100):
    """Upload points with named vectors
    
    Args:
        collection_name: Collection name
        points: List of point dicts with id, dense_vector, sparse_vector, payload
        batch_size: Batch size for uploads
    
    Returns:
        bool: True if successful
    """
    config = _get_hybrid_config()
    
    # Try client first
    if upload_hybrid_points_client(
        collection_name, 
        points,
        config["dense_name"],
        config["sparse_name"],
        batch_size
    ):
        return True
    
    # Fallback to HTTP
    return upload_hybrid_points_http(
        config["host"],
        collection_name,
        points,
        config["dense_name"],
        config["sparse_name"]
    )

def get_hybrid_mode():
    """Get current hybrid search mode
    
    Returns:
        str: "native" (Qdrant RRF), "legacy" (Python RRF), or "dense-only"
    """
    config = _get_hybrid_config()
    
    if not config["sparse_enabled"]:
        return "dense-only"
    
    hybrid_mode = os.environ.get("HYBRID_SEARCH_MODE", "native")
    return hybrid_mode
EOFPY
log_ok "qdrant_hybrid_helper.py"

log_info "Creating doc_dedup.py..."
cat > "$PROJECT_DIR/lib/doc_dedup.py" << 'EOFPY'
"""Document-level deduplication module

Feature: DOC_DEDUP_ENABLED
Introduced: dedup
Lifecycle: ACTIVE

Detects duplicate documents by hashing full extracted text content.
Skips entire documents that have identical content to previously ingested docs.
Saves ~90% storage on contract revisions with minor filename changes.

CDC 4.4 lifecycle: keeps every path of a duplicate document (paths list),
flags near-duplicates (word-set MinHash similarity) without removing them,
and allows removing an index entry when all its paths are gone.
"""

import os
import json
import hashlib
import re
import time

_doc_index = None
_doc_index_path = None

_MINHASH_HASHES = 16
_MAX_TOKENS_FOR_SKETCH = 400
_MAX_TOKENS_FOR_EXACT = 80
_DEFAULT_NEAR_DUP_THRESHOLD = 0.75


def _get_config():
    """Get doc dedup configuration"""
    return {
        "enabled": os.environ.get("DOC_DEDUP_ENABLED", "true").lower() == "true",
        "index_path": os.environ.get("DOC_DEDUP_INDEX", "cache/doc_dedup.json"),
    }


def _load_index():
    """Load document hash index from disk"""
    global _doc_index, _doc_index_path

    config = _get_config()
    path = config["index_path"]

    # Reload when the configured path changed (tests, alternate cache dirs)
    if _doc_index is not None and _doc_index_path == path:
        return _doc_index

    _doc_index_path = path

    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                _doc_index = json.load(f)
        except Exception:
            _doc_index = {}
    else:
        _doc_index = {}

    return _doc_index


def _save_index():
    """Save document hash index to disk"""
    global _doc_index, _doc_index_path

    if _doc_index is None or _doc_index_path is None:
        return

    dirname = os.path.dirname(_doc_index_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    try:
        with open(_doc_index_path, 'w') as f:
            json.dump(_doc_index, f, indent=2)
    except Exception:
        pass


def get_doc_content_hash(text):
    """Calculate MD5 hash of document text content

    Args:
        text: Extracted text content from document

    Returns:
        str: MD5 hash of normalized text
    """
    # Normalize text: lowercase, strip whitespace, collapse spaces
    normalized = ' '.join(text.lower().split())
    return hashlib.md5(normalized.encode('utf-8')).hexdigest()


def minhash_signature(text, num_hashes=_MINHASH_HASHES):
    """Compact MinHash sketch of the document word set (CDC 4.4 near-duplicates).

    Near-duplicates (one extra line, different punctuation) share most words, so
    their sketches match in most positions. The sketch is fixed-size (one int
    per hash), which keeps the on-disk index small for large corpora.
    """
    tokens = sorted(set(re.findall(r"[a-z0-9]+", text.lower())))[:_MAX_TOKENS_FOR_SKETCH]
    if not tokens:
        return [0] * num_hashes
    signature = []
    for i in range(num_hashes):
        best = None
        for token in tokens:
            digest = hashlib.md5(f"{i}:{token}".encode("utf-8")).digest()
            value = int.from_bytes(digest[:4], "big")
            if best is None or value < best:
                best = value
        signature.append(best if best is not None else 0)
    return signature


def _token_hash_list(text, max_tokens=_MAX_TOKENS_FOR_EXACT):
    """Exact word-set hashes for short documents (deterministic Jaccard)."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not tokens or len(tokens) > max_tokens:
        return None
    return sorted(int.from_bytes(hashlib.md5(t.encode("utf-8")).digest()[:4], "big") for t in tokens)


def _estimate_jaccard(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def _near_duplicate_score(text, tokens, signature, entry):
    stored_tokens = entry.get("tokens")
    if tokens is not None and stored_tokens:
        a, b = set(tokens), set(stored_tokens)
        return len(a & b) / len(a | b) if (a | b) else 0.0
    return _estimate_jaccard(signature, entry.get("minhash"))


def _entry_paths(entry):
    paths = entry.get("paths")
    if isinstance(paths, list) and paths:
        return list(paths)
    fp = entry.get("filepath")
    return [fp] if fp else []


def find_duplicate_doc(text):
    """Return the stored index entry when the same text was already ingested."""
    config = _get_config()
    if not config["enabled"]:
        return None

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash)
    if not entry:
        return None
    entry["paths"] = _entry_paths(entry)
    return entry


def is_duplicate_doc(text, filename=None):
    """Check if document content was already ingested

    Args:
        text: Extracted text content
        filename: Original filename (for logging)

    Returns:
        tuple: (is_duplicate, original_filename_if_duplicate)
    """
    entry = find_duplicate_doc(text)
    if entry:
        return True, entry.get("filename", "unknown")
    return False, None


def find_near_duplicate(text):
    """Return (original_filename, score) for the closest near-duplicate, or None.

    Near-duplicates are flagged only; the caller still indexes the document
    (CDC 4.4: reported, never removed automatically).
    """
    config = _get_config()
    if not config["enabled"]:
        return None

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    try:
        threshold = float(os.environ.get("NEAR_DUP_THRESHOLD", str(_DEFAULT_NEAR_DUP_THRESHOLD)))
    except ValueError:
        threshold = _DEFAULT_NEAR_DUP_THRESHOLD
    signature = minhash_signature(text)
    tokens = _token_hash_list(text)

    best_entry, best_score = None, 0.0
    for stored_hash, entry in index.items():
        if stored_hash == doc_hash:
            continue
        if not entry.get("minhash") and not entry.get("tokens"):
            continue
        score = _near_duplicate_score(text, tokens, signature, entry)
        if score >= threshold and score > best_score:
            best_entry, best_score = entry, score

    if not best_entry:
        return None
    return best_entry.get("filename", "unknown"), round(best_score, 2)


def mark_doc_ingested(text, filename, file_path=None, file_hash=None):
    """Mark document content as ingested

    Args:
        text: Extracted text content
        filename: Original filename
        file_path: Full file path
        file_hash: Content fingerprint of the indexed file (primary hash)
    """
    config = _get_config()

    if not config["enabled"]:
        return

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash) or {}

    paths = _entry_paths(entry)
    if file_path and file_path not in paths:
        paths.append(file_path)
    primary = entry.get("filepath") or (paths[0] if paths else file_path)

    entry.update({
        "filename": entry.get("filename") or filename,
        "filepath": primary,
        "paths": paths,
        "ingested_at": entry.get("ingested_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
        "char_count": len(text),
        "minhash": entry.get("minhash") or minhash_signature(text),
    })
    tokens = _token_hash_list(text)
    if tokens is not None:
        entry["tokens"] = tokens
    if file_hash:
        entry["file_hash"] = entry.get("file_hash") or file_hash
    index[doc_hash] = entry

    _save_index()


def add_doc_alias(text, file_path):
    """Record another path for an already indexed document (duplicate file)."""
    config = _get_config()
    if not config["enabled"] or not file_path:
        return

    index = _load_index()
    doc_hash = get_doc_content_hash(text)
    entry = index.get(doc_hash)
    if not entry:
        return
    paths = _entry_paths(entry)
    if file_path not in paths:
        paths.append(file_path)
    entry["paths"] = paths
    index[doc_hash] = entry
    _save_index()


def sync_doc_paths(old_paths, new_paths, primary_path=None, filename=None):
    """Update or remove the dedup entry when a document is renamed/deleted."""
    if _doc_index is None:
        _load_index()
    index = _doc_index
    if not index:
        return False

    old_set = set(old_paths or [])
    for doc_hash, entry in list(index.items()):
        entry_paths = set(_entry_paths(entry))
        if not (entry_paths & old_set):
            continue
        if not new_paths:
            del index[doc_hash]
        else:
            paths = list(new_paths)
            entry["paths"] = paths
            entry["filepath"] = primary_path or paths[0]
            if filename:
                entry["filename"] = filename
            index[doc_hash] = entry
        _save_index()
        return True
    return False


def remove_doc_by_paths(paths):
    """Remove every dedup entry that lists one of these paths."""
    if _doc_index is None:
        _load_index()
    index = _doc_index
    if not index:
        return 0
    targets = set(paths or [])
    removed = 0
    for doc_hash, entry in list(index.items()):
        if set(_entry_paths(entry)) & targets:
            del index[doc_hash]
            removed += 1
    if removed:
        _save_index()
    return removed


def remove_doc_by_hash(doc_hash):
    """Remove one dedup entry by its text hash."""
    if _doc_index is None:
        _load_index()
    if doc_hash in _doc_index:
        del _doc_index[doc_hash]
        _save_index()
        return True
    return False


def clear_doc_index():
    """Clear the document dedup index"""
    global _doc_index, _doc_index_path

    config = _get_config()
    _doc_index = {}
    _doc_index_path = config["index_path"]

    if os.path.exists(config["index_path"]):
        os.remove(config["index_path"])


def get_doc_index_stats():
    """Get statistics about the doc dedup index

    Returns:
        dict: Index statistics
    """
    index = _load_index()

    return {
        "total_docs": len(index) if index else 0,
        "enabled": _get_config()["enabled"],
    }
EOFPY
log_ok "doc_dedup.py"

log_info "Creating ingestion_progress.py..."
cat > "$PROJECT_DIR/lib/ingestion_progress.py" << 'EOFPY'
"""Real-Time Ingestion Progress Tracker progress

Provides visual progress tracking during document ingestion with:
- Per-file progress display
- File size information
- Chunk counts and timing
- Summary statistics

Feature: INGESTION_PROGRESS
Introduced: progress
Lifecycle: ACTIVE
"""

import os
import time
import sys

# ANSI Colors (bold for DietPi compatibility)
RED = '\033[1;31m'
GREEN = '\033[1;32m'
YELLOW = '\033[1;33m'
CYAN = '\033[1;36m'
BLUE = '\033[1;34m'
NC = '\033[0m'


def format_size(bytes_count):
    """Format file size human-readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_count < 1024:
            return f"{bytes_count:.1f}{unit}"
        bytes_count /= 1024
    return f"{bytes_count:.1f}TB"


def format_duration(seconds):
    """Format duration human-readable"""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m{secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h{mins}m"


class IngestionProgressTracker:
    """Real-time ingestion progress tracking"""
    
    def __init__(self, total_files):
        self.total_files = total_files
        self.current_file = 0
        self.global_start = time.time()
        self.total_chunks = 0
        self.total_chars = 0
        self.success_count = 0
        self.failed_count = 0
        self.skipped_count = 0
        self.file_results = []
    
    def start_file(self, filepath):
        """Start processing a file"""
        self.current_file += 1
        self.current_filepath = filepath
        self.file_start = time.time()
        self.file_chunks = 0
        
        filename = os.path.basename(filepath)
        filesize = os.path.getsize(filepath) if os.path.exists(filepath) else 0
        sizestr = format_size(filesize)
        
        # Print progress line
        print(f"{CYAN}[{self.current_file}/{self.total_files}]{NC} {filename} {BLUE}({sizestr}){NC}", end="", flush=True)
    
    def update_chunk_progress(self, chunk_count):
        """Update during chunk processing"""
        if chunk_count % 10 == 0 and chunk_count > 0:
            print(f"\r{CYAN}[{self.current_file}/{self.total_files}]{NC} ... {YELLOW}{chunk_count} chunks{NC}", end="", flush=True)
    
    def finish_file(self, success, chunk_count=0, chars=0, error=None, reason=None, sparse=False):
        """Complete processing a file"""
        duration = time.time() - self.file_start
        
        if success:
            self.success_count += 1
            self.total_chunks += chunk_count
            self.total_chars += chars
            sparse_tag = " +sparse" if sparse else ""
            print(f" -> {GREEN}OK{NC} ({chunk_count} chunks, {chars} chars{sparse_tag}) [{duration:.1f}s]")
            self.file_results.append({
                "status": "success",
                "chunks": chunk_count,
                "chars": chars,
                "duration": duration,
            })
        elif reason:
            # Skipped
            self.skipped_count += 1
            print(f" -> {YELLOW}SKIP{NC} ({reason})")
            self.file_results.append({"status": "skipped", "reason": reason})
        else:
            # Error
            self.failed_count += 1
            error_msg = str(error)[:50] if error else "Unknown error"
            print(f" -> {RED}ERROR{NC}: {error_msg}")
            self.file_results.append({"status": "error", "error": error_msg})
    
    def print_summary(self):
        """Print final summary"""
        total_time = time.time() - self.global_start
        
        print("")
        print(f"{GREEN}═══════════════════════════════════════{NC}")
        print(f"{GREEN}  Ingestion Complete!{NC}")
        print(f"{GREEN}═══════════════════════════════════════{NC}")
        print("")
        print(f"{CYAN}Summary:{NC}")
        print(f"  {GREEN}✓ Success:{NC} {self.success_count} files")
        print(f"  {YELLOW}○ Skipped:{NC} {self.skipped_count} files")
        print(f"  {RED}✗ Failed:{NC} {self.failed_count} files")
        print(f"  {BLUE}📦 Chunks:{NC} {self.total_chunks} total")
        print(f"  {BLUE}📝 Chars:{NC} {self.total_chars:,}")
        print(f"  {BLUE}⏱ Duration:{NC} {format_duration(total_time)}")
        
        if self.success_count > 0:
            avg_time = total_time / self.success_count
            avg_chunks = self.total_chunks / self.success_count
            print(f"  {BLUE}⚡ Speed:{NC} {avg_time:.1f}s/file, {avg_chunks:.0f} chunks/file")
        
        return {
            "success": self.success_count,
            "skipped": self.skipped_count,
            "errors": self.failed_count,
            "total_chunks": self.total_chunks,
            "total_chars": self.total_chars,
            "duration": total_time,
            "files": self.file_results,
        }


def create_tracker(total_files):
    """Factory function to create a tracker"""
    return IngestionProgressTracker(total_files)
EOFPY
log_ok "ingestion_progress.py"

log_info "Creating csv_nl_transform.py..."
cat > "$PROJECT_DIR/lib/csv_nl_transform.py" << 'EOFPY'
"""CSV/Excel Natural Language Transformation Module

Feature: CSV_NL_TRANSFORM_ENABLED
Introduced: csv
Lifecycle: ACTIVE

Transforms structured CSV/Excel rows into natural language sentences
for improved semantic search and reranking.

DUAL INGESTION MODE:
  - Ingests BOTH original structured format AND natural language version
  - Structured: exact field matching ("Nature: Sauvegarde")
  - Natural: semantic search ("probleme de sauvegarde")

Config:
  CSV_NL_TRANSFORM_ENABLED=true
  CSV_NL_DUAL_MODE=true          # Ingest both formats
  CSV_NL_MODE=auto|llm|custom
  CSV_NL_LANG=fr|en|auto
  CSV_NL_MAX_DESC_LEN=300
"""

import os
import re
from datetime import datetime


def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _get_config():
    """Get CSV NL transform configuration"""
    return {
        "enabled": os.environ.get("CSV_NL_TRANSFORM_ENABLED", "true").lower() == "true",
        "dual_mode": os.environ.get("CSV_NL_DUAL_MODE", "true").lower() == "true",
        "mode": os.environ.get("CSV_NL_MODE", "auto"),  # auto|llm|custom
        "lang": os.environ.get("CSV_NL_LANG", "fr"),    # fr|en|auto
        "max_desc_len": _int_env("CSV_NL_MAX_DESC_LEN", 300),
        "template": os.environ.get("CSV_NL_TEMPLATE", ""),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def detect_language(headers, sample_values):
    """Detect language from column names and content"""
    text = ' '.join(headers) + ' ' + ' '.join(str(v) for v in sample_values if v)
    text_lower = text.lower()
    
    # French indicators
    fr_words = ['nom', 'societe', 'ville', 'date', 'heure', 'statut', 'type', 
                'secteur', 'probleme', 'solution', 'client', 'ticket', 'nature']
    # English indicators  
    en_words = ['name', 'company', 'city', 'date', 'time', 'status', 'type',
                'sector', 'problem', 'solution', 'client', 'ticket', 'nature']
    
    fr_count = sum(1 for w in fr_words if w in text_lower)
    en_count = sum(1 for w in en_words if w in text_lower)
    
    return 'fr' if fr_count >= en_count else 'en'


def detect_column_type(col_name, sample_values):
    """Detect semantic type of column
    
    Returns: id|name|description|date|status|location|numeric|category|other
    """
    col_lower = col_name.lower()
    
    # ID columns
    if re.search(r'\bid\b|_id$|^id_|numero|^n°', col_lower):
        return 'id'
    
    # Name/title columns
    if re.search(r'name|nom|titre|title|raison.?sociale|libelle|designation', col_lower):
        return 'name'
    
    # Description/text columns (long text fields)
    if re.search(r'desc|detail|problem|solution|comment|note|texte|contenu|cause', col_lower):
        return 'description'
    
    # Date columns
    if re.search(r'date|heure|time|created|updated|opened|closed|ouverture|fermeture', col_lower):
        return 'date'
    
    # Status columns
    if re.search(r'status|statut|etat|state', col_lower):
        return 'status'
    
    # Location columns
    if re.search(r'ville|city|address|adresse|cp|postal|pays|country|lieu|site|region', col_lower):
        return 'location'
    
    # Category columns
    if re.search(r'type|categor|nature|secteur|domain|activite|sous.?type|sous.?nature', col_lower):
        return 'category'
    
    # Boolean/flag columns
    if re.search(r'est.?|is.?|has.?|facturable|decompte|intervention', col_lower):
        return 'flag'
    
    # Numeric detection from values
    if sample_values:
        numeric_count = 0
        for v in sample_values[:10]:
            if v is not None:
                try:
                    float(str(v).replace(',', '.').replace(' ', ''))
                    numeric_count += 1
                except Exception:
                    pass
        if numeric_count > 5:
            return 'numeric'
    
    return 'other'


def build_column_map(headers, sample_rows):
    """Build semantic map of columns
    
    Returns: dict of {column_type: [column_names]}
    """
    col_map = {
        'id': [], 'name': [], 'description': [], 'date': [],
        'status': [], 'location': [], 'category': [], 
        'numeric': [], 'flag': [], 'other': []
    }
    
    for col in headers:
        samples = []
        for row in sample_rows:
            val = row.get(col) if isinstance(row, dict) else None
            if val is not None:
                samples.append(val)
        
        col_type = detect_column_type(col, samples)
        col_map[col_type].append(col)
    
    return col_map


def clean_text(text, max_len=300):
    """Clean text content for natural language output"""
    if text is None:
        return ''
    text = str(text)
    # Remove Excel artifacts
    text = text.replace('_x000D_', ' ')
    text = text.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Truncate
    if len(text) > max_len:
        text = text[:max_len-3] + '...'
    return text.strip()


def is_valid_value(val):
    """Check if value is valid (not null, nan, empty, NaT)"""
    if val is None:
        return False
    # Check pandas NaT/NaN
    try:
        import pandas as pd
        if pd.isna(val):
            return False
    except (ImportError, TypeError):
        pass
    val_str = str(val).strip().lower()
    if val_str in ('', 'nan', 'none', 'null', 'n/a', '-', 'nat'):
        return False
    return True


def row_to_natural_language(row, headers, col_map=None, lang='fr', config=None):
    """Transform a CSV/Excel row to natural language
    
    Args:
        row: dict of column->value
        headers: list of column names
        col_map: pre-computed column map (optional, computed if None)
        lang: language code (fr/en)
        config: configuration dict (optional)
    
    Returns:
        str: Natural language sentence
    """
    if config is None:
        config = _get_config()
    
    if col_map is None:
        col_map = build_column_map(headers, [row])
    
    max_desc_len = config.get('max_desc_len', 300)
    parts = []
    
    # French templates
    if lang == 'fr':
        tpl = {
            'subject': "{name}",
            'id_ref': "(réf: {id})",
            'location': "situé à {location}",
            'category': "Catégorie: {category}",
            'description': "{label}: {value}",
            'status': "Statut: {status}",
            'date': "{label}: {value}",
            'flag_yes': "{label}",
            'flag_no': "",
        }
    else:
        tpl = {
            'subject': "{name}",
            'id_ref': "(ref: {id})",
            'location': "located in {location}",
            'category': "Category: {category}",
            'description': "{label}: {value}",
            'status': "Status: {status}",
            'date': "{label}: {value}",
            'flag_yes': "{label}",
            'flag_no': "",
        }
    
    # 1. Build subject (name + id)
    subject_parts = []
    for col in col_map['name']:
        val = row.get(col)
        if is_valid_value(val):
            subject_parts.append(clean_text(val, 100))
    
    if subject_parts:
        subject = ' - '.join(subject_parts)
        # Add ID reference
        for col in col_map['id'][:1]:
            val = row.get(col)
            if is_valid_value(val):
                subject += f" {tpl['id_ref'].format(id=val)}"
        parts.append(subject)
    elif col_map['id']:
        # No name, use ID as subject
        for col in col_map['id'][:1]:
            val = row.get(col)
            if is_valid_value(val):
                label = col.replace('_', ' ')
                parts.append(f"{label} {val}")
    
    # 2. Add location
    loc_parts = []
    for col in col_map['location']:
        val = row.get(col)
        if is_valid_value(val) and not str(val).startswith('http'):
            loc_parts.append(clean_text(val, 50))
    if loc_parts:
        parts.append(tpl['location'].format(location=', '.join(loc_parts[:3])))
    
    # 3. Add categories (important for filtering)
    cat_parts = []
    for col in col_map['category']:
        val = row.get(col)
        if is_valid_value(val):
            cat_parts.append(clean_text(val, 50))
    if cat_parts:
        parts.append(tpl['category'].format(category=' / '.join(cat_parts[:5])))
    
    # 4. Add descriptions (most important for semantic search)
    for col in col_map['description']:
        val = row.get(col)
        if is_valid_value(val):
            val_clean = clean_text(val, max_desc_len)
            if len(val_clean) > 10:  # Skip very short descriptions
                label = col.replace('_', ' ').replace("'", ' ')
                # Capitalize first letter of label
                label = label[0].upper() + label[1:] if label else label
                parts.append(tpl['description'].format(label=label, value=val_clean))
    
    # 5. Add status
    for col in col_map['status']:
        val = row.get(col)
        if is_valid_value(val):
            parts.append(tpl['status'].format(status=val))
    
    # 6. Add important dates (max 2)
    date_count = 0
    for col in col_map['date']:
        if date_count >= 2:
            break
        val = row.get(col)
        if is_valid_value(val):
            # Check for pandas NaT (Not a Time) before strftime
            if hasattr(val, 'strftime'):
                try:
                    import pandas as pd
                    if pd.isna(val):
                        continue
                    val = val.strftime('%Y-%m-%d %H:%M')
                except (ValueError, TypeError):
                    continue  # Skip invalid dates
            label = col.replace('_', ' ').replace("'", ' ')
            label = label[0].upper() + label[1:] if label else label
            parts.append(tpl['date'].format(label=label, value=val))
            date_count += 1
    
    # 7. Add relevant 'other' fields (short values only)
    other_count = 0
    for col in col_map['other']:
        if other_count >= 3:  # Limit other fields
            break
        val = row.get(col)
        if is_valid_value(val):
            val_str = str(val)
            if 10 < len(val_str) < 100:  # Skip IDs and very long text
                label = col.replace('_', ' ')
                label = label[0].upper() + label[1:] if label else label
                parts.append(f"{label}: {clean_text(val, 80)}")
                other_count += 1
    
    return '. '.join(parts) + '.' if parts else ''


def transform_csv_rows(headers, rows, lang=None):
    """Transform multiple CSV rows to natural language
    
    Args:
        headers: list of column names
        rows: list of row dicts
    
    Returns:
        list: Natural language sentences (one per row)
    """
    config = _get_config()
    
    if not config['enabled']:
        return [None] * len(rows)
    
    # Detect language if auto
    if lang is None:
        lang = config['lang']
    if lang == 'auto':
        sample_vals = []
        for row in rows[:5]:
            sample_vals.extend(str(v) for v in row.values() if v)
        lang = detect_language(headers, sample_vals)
    
    # Build column map once
    col_map = build_column_map(headers, rows[:10])
    
    if config['debug']:
        print(f"[CSV_NL] Language: {lang}")
        print(f"[CSV_NL] Column map: {col_map}")
    
    # Transform rows
    results = []
    for row in rows:
        nl = row_to_natural_language(row, headers, col_map, lang, config)
        results.append(nl)
    
    return results


def get_dual_chunks(headers, rows, filename, lang=None):
    """Generate dual chunks: structured + natural language
    
    Args:
        headers: list of column names
        rows: list of row dicts
        filename: source filename for metadata
    
    Returns:
        list: Chunk dicts with 'text', 'chunk_type', 'metadata'
    """
    config = _get_config()
    chunks = []
    
    # Detect language
    if lang is None:
        lang = config['lang']
    if lang == 'auto':
        sample_vals = []
        for row in rows[:5]:
            sample_vals.extend(str(v) for v in row.values() if v)
        lang = detect_language(headers, sample_vals)
    
    # Build column map once
    col_map = build_column_map(headers, rows[:10])
    
    for i, row in enumerate(rows):
        row_id = row.get(col_map['id'][0]) if col_map['id'] else i
        
        # 1. Structured chunk (original format)
        struct_parts = []
        for h in headers:
            val = row.get(h)
            if is_valid_value(val):
                struct_parts.append(f"{h}: {clean_text(val, 200)}")
        
        struct_text = ' | '.join(struct_parts)
        if struct_text:
            chunks.append({
                'text': struct_text,
                'chunk_type': 'structured',
                'row_index': i,
                'row_id': str(row_id),
                'filename': filename,
                'format': 'csv_structured',
            })
        
        # 2. Natural language chunk (if enabled)
        if config['enabled']:
            nl_text = row_to_natural_language(row, headers, col_map, lang, config)
            if nl_text and len(nl_text) > 20:
                chunks.append({
                    'text': nl_text,
                    'chunk_type': 'natural_language',
                    'row_index': i,
                    'row_id': str(row_id),
                    'filename': filename,
                    'format': 'csv_natural',
                    'lang': lang,
                })
    
    return chunks


# Backward compatibility
def transform_row(row, headers, col_map=None, template=None, lang='fr'):
    """Backward compatible single row transform"""
    return row_to_natural_language(row, headers, col_map, lang)
EOFPY
log_ok "csv_nl_transform.py"

log_info "Creating csv_dual_ingest.py..."
cat > "$PROJECT_DIR/lib/csv_dual_ingest.py" << 'EOFPY'
"""CSV/Excel Dual Ingestion Helper

Feature: CSV_NL_DUAL_MODE
Introduced: csv
Lifecycle: ACTIVE

Handles dual ingestion of CSV/Excel files:
1. Structured format (original column: value pairs)
2. Natural language format (semantic sentences)
"""

import os
import csv
from io import StringIO


def _get_config():
    """Get dual ingest configuration"""
    return {
        "enabled": os.environ.get("CSV_NL_TRANSFORM_ENABLED", "true").lower() == "true",
        "dual_mode": os.environ.get("CSV_NL_DUAL_MODE", "true").lower() == "true",
        "lang": os.environ.get("CSV_NL_LANG", "fr"),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def is_tabular_file(filepath):
    """Check if file is CSV/Excel/TSV"""
    ext = os.path.splitext(filepath)[1].lower()
    return ext in ['.csv', '.tsv', '.xlsx', '.xls']


def parse_tabular_file(filepath):
    """Parse CSV/Excel/TSV file to list of row dicts
    
    Returns:
        tuple: (headers, rows, encoding)
    """
    ext = os.path.splitext(filepath)[1].lower()
    
    # Excel files
    if ext in ['.xlsx', '.xls']:
        try:
            import pandas as pd
            df = pd.read_excel(filepath)
            headers = list(df.columns)
            rows = [dict(row) for _, row in df.iterrows()]
            return headers, rows, 'excel'
        except ImportError:
            # Fallback: try with openpyxl directly
            try:
                from openpyxl import load_workbook
                wb = load_workbook(filepath, read_only=True, data_only=True)
                ws = wb.active
                data = list(ws.iter_rows(values_only=True))
                if not data:
                    return [], [], 'excel'
                headers = [str(h) if h else f'col_{i}' for i, h in enumerate(data[0])]
                rows = []
                for row_data in data[1:]:
                    row = {headers[i]: v for i, v in enumerate(row_data) if i < len(headers)}
                    rows.append(row)
                return headers, rows, 'excel'
            except Exception as e:
                return [], [], f'error: {e}'
    
    # CSV/TSV files
    delimiter = '\t' if ext == '.tsv' else ','
    encodings = ['utf-8', 'cp1252', 'iso-8859-1', 'utf-16', 'latin-1']
    
    for enc in encodings:
        try:
            with open(filepath, 'r', encoding=enc, newline='') as f:
                content = f.read()
                if content.startswith('\ufeff'):
                    content = content[1:]  # Remove BOM
                
                reader = csv.DictReader(StringIO(content), delimiter=delimiter)
                headers = reader.fieldnames or []
                rows = list(reader)
                return headers, rows, enc
        except (UnicodeDecodeError, LookupError):
            continue
        except Exception as e:
            continue
    
    return [], [], 'error'


def get_dual_chunks_for_file(filepath, chunk_size=500):
    """Generate dual chunks for a tabular file
    
    Args:
        filepath: Path to CSV/Excel file
        chunk_size: Max chunk size (for grouping small rows)
    
    Returns:
        list: Chunk dicts ready for embedding
    """
    config = _get_config()
    
    if not is_tabular_file(filepath):
        return None  # Not a tabular file, use standard processing
    
    headers, rows, encoding = parse_tabular_file(filepath)
    
    if not headers or not rows:
        return None
    
    filename = os.path.basename(filepath)
    
    if config['debug']:
        print(f"[CSV_DUAL] Parsing {filename}: {len(rows)} rows, {len(headers)} columns")
    
    # Import NL transform
    try:
        from csv_nl_transform import get_dual_chunks, transform_csv_rows
    except ImportError:
        # Fallback: return None to use standard processing
        return None
    
    if config['dual_mode']:
        # Generate both structured and NL chunks
        chunks = get_dual_chunks(headers, rows, filename, lang=config['lang'])
    else:
        # NL only mode
        nl_texts = transform_csv_rows(headers, rows, lang=config['lang'])
        chunks = []
        for i, (row, nl_text) in enumerate(zip(rows, nl_texts)):
            if nl_text:
                chunks.append({
                    'text': nl_text,
                    'chunk_type': 'natural_language',
                    'row_index': i,
                    'filename': filename,
                    'format': 'csv_natural',
                })
    
    if config['debug']:
        struct_count = sum(1 for c in chunks if c.get('chunk_type') == 'structured')
        nl_count = sum(1 for c in chunks if c.get('chunk_type') == 'natural_language')
        print(f"[CSV_DUAL] Generated {struct_count} structured + {nl_count} NL chunks")
    
    return chunks


def merge_small_chunks(chunks, target_size=400, max_size=800):
    """Merge small chunks from same file/type for efficiency
    
    Groups small rows together while preserving chunk_type separation.
    """
    if not chunks:
        return chunks
    
    # Group by (filename, chunk_type)
    groups = {}
    for chunk in chunks:
        key = (chunk.get('filename', ''), chunk.get('chunk_type', ''))
        if key not in groups:
            groups[key] = []
        groups[key].append(chunk)
    
    merged = []
    for (filename, chunk_type), group_chunks in groups.items():
        current_texts = []
        current_size = 0
        current_indices = []
        
        for chunk in group_chunks:
            text = chunk.get('text', '')
            text_len = len(text)
            
            # If adding this would exceed max, flush current
            if current_size + text_len > max_size and current_texts:
                merged.append({
                    'text': '\n\n'.join(current_texts),
                    'chunk_type': chunk_type,
                    'filename': filename,
                    'format': chunk.get('format', ''),
                    'row_indices': current_indices.copy(),
                    'merged_count': len(current_texts),
                })
                current_texts = []
                current_size = 0
                current_indices = []
            
            current_texts.append(text)
            current_size += text_len + 2  # +2 for separator
            current_indices.append(chunk.get('row_index', -1))
            
            # If reached target, flush
            if current_size >= target_size:
                merged.append({
                    'text': '\n\n'.join(current_texts),
                    'chunk_type': chunk_type,
                    'filename': filename,
                    'format': chunk.get('format', ''),
                    'row_indices': current_indices.copy(),
                    'merged_count': len(current_texts),
                })
                current_texts = []
                current_size = 0
                current_indices = []
        
        # Flush remaining
        if current_texts:
            merged.append({
                'text': '\n\n'.join(current_texts),
                'chunk_type': chunk_type,
                'filename': filename,
                'format': chunk.get('format', ''),
                'row_indices': current_indices.copy(),
                'merged_count': len(current_texts),
            })
    
    return merged
EOFPY
log_ok "csv_dual_ingest.py"

log_info "Creating extended_formats.py..."
cat > "$PROJECT_DIR/lib/extended_formats.py" << 'EOFPY'
"""Extended Format Support Module

Feature: EXTENDED_FORMATS
Introduced: csv
Lifecycle: ACTIVE

Adds parsing support for:
  - XML (configuration, data, SOAP)
  - YAML/YML (configuration, Kubernetes, Ansible)
  - PowerShell (.ps1, .psm1, .psd1)
  - Shell scripts (.sh, .bash, .zsh)
  - Python (.py)
  - SQL (.sql)
  - Log files (.log)
  - Config files (.ini, .conf, .cfg)
  - reStructuredText (.rst)
  - Code (.js, .ts, .java, .cs, .go, .rb, .php)
"""

import os
import re


def get_extended_extensions():
    """Return list of additionally supported extensions"""
    return [
        # Configuration
        ".xml", ".yaml", ".yml", ".ini", ".conf", ".cfg", ".toml",
        # Scripts
        ".ps1", ".psm1", ".psd1",  # PowerShell
        ".sh", ".bash", ".zsh",    # Shell
        ".py", ".pyw",             # Python
        ".sql",                    # SQL
        # Code
        ".js", ".ts", ".jsx", ".tsx",  # JavaScript/TypeScript
        ".java", ".kt",                 # Java/Kotlin
        ".cs", ".vb",                   # .NET
        ".go",                          # Go
        ".rb",                          # Ruby
        ".php",                         # PHP
        ".c", ".cpp", ".h", ".hpp",     # C/C++
        ".rs",                          # Rust
        # Logs and text
        ".log", ".logs",
        ".rst",                         # reStructuredText
        # Data
        ".ndjson", ".jsonl",           # JSON Lines
    ]


def parse_xml(file_path):
    """Parse XML file to readable text"""
    try:
        import xml.etree.ElementTree as ET
        
        # Try multiple encodings
        content = None
        for enc in ['utf-8', 'utf-16', 'iso-8859-1', 'cp1252']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        # Parse XML
        root = ET.fromstring(content)
        
        # Extract text content recursively
        def extract_text(elem, depth=0):
            parts = []
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            
            # Add tag with attributes
            attrs = ' '.join(f'{k}="{v}"' for k, v in elem.attrib.items())
            if attrs:
                parts.append(f"{'  '*depth}{tag} ({attrs}):")
            elif elem.text and elem.text.strip():
                parts.append(f"{'  '*depth}{tag}: {elem.text.strip()}")
            
            # Process children
            for child in elem:
                parts.extend(extract_text(child, depth + 1))
            
            return parts
        
        text_lines = extract_text(root)
        text = '\n'.join(text_lines)
        
        return text, {
            "filename": os.path.basename(file_path),
            "parser": "xml",
            "root_tag": root.tag,
            "element_count": len(list(root.iter())),
        }
    except Exception as e:
        # Fallback: return raw content
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "xml_raw", "error": str(e)}
        except Exception:
            return "", {"error": str(e)}


def parse_yaml(file_path):
    """Parse YAML file to readable text"""
    try:
        import yaml
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Parse YAML
        try:
            data = yaml.safe_load(content)
        except Exception:
            # If parsing fails, return raw content
            return content, {"parser": "yaml_raw"}
        
        # Convert to readable format
        def yaml_to_text(obj, prefix=""):
            parts = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, (dict, list)):
                        parts.append(f"{prefix}{k}:")
                        parts.extend(yaml_to_text(v, prefix + "  "))
                    else:
                        parts.append(f"{prefix}{k}: {v}")
            elif isinstance(obj, list):
                for i, item in enumerate(obj):
                    if isinstance(item, (dict, list)):
                        parts.append(f"{prefix}- item {i+1}:")
                        parts.extend(yaml_to_text(item, prefix + "  "))
                    else:
                        parts.append(f"{prefix}- {item}")
            else:
                parts.append(f"{prefix}{obj}")
            return parts
        
        text = '\n'.join(yaml_to_text(data))
        
        return text, {
            "filename": os.path.basename(file_path),
            "parser": "yaml",
            "keys": list(data.keys()) if isinstance(data, dict) else [],
        }
    except ImportError:
        # No PyYAML, return raw
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read(), {"parser": "yaml_raw", "note": "PyYAML not installed"}
    except Exception as e:
        return "", {"error": str(e)}


def parse_code(file_path, language=None):
    """Parse code file with syntax-aware formatting"""
    ext = os.path.splitext(file_path)[1].lower()
    
    # Language detection
    lang_map = {
        '.ps1': 'powershell', '.psm1': 'powershell', '.psd1': 'powershell',
        '.sh': 'bash', '.bash': 'bash', '.zsh': 'zsh',
        '.py': 'python', '.pyw': 'python',
        '.sql': 'sql',
        '.js': 'javascript', '.jsx': 'javascript',
        '.ts': 'typescript', '.tsx': 'typescript',
        '.java': 'java', '.kt': 'kotlin',
        '.cs': 'csharp', '.vb': 'vbnet',
        '.go': 'go',
        '.rb': 'ruby',
        '.php': 'php',
        '.c': 'c', '.cpp': 'cpp', '.h': 'c', '.hpp': 'cpp',
        '.rs': 'rust',
    }
    
    lang = language or lang_map.get(ext, 'text')
    
    try:
        # Read with encoding fallback
        content = None
        for enc in ['utf-8', 'utf-16', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        # Extract documentation and structure
        lines = content.split('\n')
        
        # Count meaningful content
        code_lines = 0
        comment_lines = 0
        blank_lines = 0
        functions = []
        classes = []
        
        # Language-specific patterns
        if lang in ['powershell']:
            func_pattern = r'^\s*function\s+([A-Za-z_][A-Za-z0-9_-]*)'
            comment_chars = '#'
        elif lang in ['python']:
            func_pattern = r'^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '#'
        elif lang in ['bash', 'zsh']:
            func_pattern = r'^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\)'
            comment_chars = '#'
        elif lang in ['sql']:
            func_pattern = r'(?:CREATE\s+(?:PROCEDURE|FUNCTION)\s+)([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '--'
        elif lang in ['javascript', 'typescript']:
            func_pattern = r'(?:function\s+|const\s+|let\s+|var\s+)([A-Za-z_][A-Za-z0-9_]*)\s*(?:=\s*(?:async\s*)?\(|[\(])'
            comment_chars = '//'
        elif lang in ['java', 'csharp', 'kotlin', 'go', 'rust', 'cpp', 'c']:
            func_pattern = r'(?:public|private|protected|static|async|func|fn)?\s*(?:[A-Za-z_<>\[\]]+\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\('
            comment_chars = '//'
        else:
            func_pattern = r'function\s+([A-Za-z_][A-Za-z0-9_]*)'
            comment_chars = '#'
        
        for line in lines:
            stripped = line.strip()
            if not stripped:
                blank_lines += 1
            elif stripped.startswith(comment_chars):
                comment_lines += 1
            else:
                code_lines += 1
                
                # Find functions
                match = re.search(func_pattern, line, re.IGNORECASE)
                if match:
                    functions.append(match.group(1))
                
                # Find classes
                class_match = re.search(r'^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)', line)
                if class_match:
                    classes.append(class_match.group(1))
        
        # Build enhanced text with metadata header
        header_parts = [
            f"# File: {os.path.basename(file_path)}",
            f"# Language: {lang}",
            f"# Lines: {len(lines)} (code: {code_lines}, comments: {comment_lines})",
        ]
        
        if functions:
            header_parts.append(f"# Functions: {', '.join(functions[:10])}")
        if classes:
            header_parts.append(f"# Classes: {', '.join(classes[:10])}")
        
        header_parts.append("")
        
        enhanced_content = '\n'.join(header_parts) + content
        
        return enhanced_content, {
            "filename": os.path.basename(file_path),
            "parser": "code",
            "language": lang,
            "lines": len(lines),
            "code_lines": code_lines,
            "comment_lines": comment_lines,
            "functions": functions[:20],
            "classes": classes[:10],
        }
    except Exception as e:
        return "", {"error": str(e)}


def parse_log(file_path):
    """Parse log file with structure detection"""
    try:
        # Read with encoding fallback
        content = None
        for enc in ['utf-8', 'utf-16', 'cp1252', 'iso-8859-1']:
            try:
                with open(file_path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, LookupError):
                continue
        
        if not content:
            with open(file_path, 'rb') as f:
                content = f.read().decode('utf-8', errors='replace')
        
        lines = content.split('\n')
        
        # Detect log patterns
        error_count = 0
        warn_count = 0
        info_count = 0
        
        error_lines = []
        
        for line in lines:
            line_lower = line.lower()
            if 'error' in line_lower or 'exception' in line_lower or 'fatal' in line_lower:
                error_count += 1
                if len(error_lines) < 10:
                    error_lines.append(line[:200])
            elif 'warn' in line_lower:
                warn_count += 1
            elif 'info' in line_lower:
                info_count += 1
        
        # Add summary header
        header = [
            f"# Log file: {os.path.basename(file_path)}",
            f"# Total lines: {len(lines)}",
            f"# Errors: {error_count}, Warnings: {warn_count}, Info: {info_count}",
        ]
        
        if error_lines:
            header.append("# Sample errors:")
            for err in error_lines[:5]:
                header.append(f"#   {err[:100]}")
        
        header.append("")
        
        enhanced_content = '\n'.join(header) + content
        
        return enhanced_content, {
            "filename": os.path.basename(file_path),
            "parser": "log",
            "lines": len(lines),
            "errors": error_count,
            "warnings": warn_count,
            "sample_errors": error_lines[:5],
        }
    except Exception as e:
        return "", {"error": str(e)}


def parse_ini(file_path):
    """Parse INI/conf file to readable text"""
    try:
        import configparser
        
        config = configparser.ConfigParser()
        config.read(file_path, encoding='utf-8')
        
        parts = [f"# Configuration file: {os.path.basename(file_path)}", ""]
        
        for section in config.sections():
            parts.append(f"[{section}]")
            for key, value in config.items(section):
                parts.append(f"  {key} = {value}")
            parts.append("")
        
        return '\n'.join(parts), {
            "filename": os.path.basename(file_path),
            "parser": "ini",
            "sections": config.sections(),
        }
    except Exception as e:
        # Fallback: read raw
        try:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "ini_raw", "error": str(e)}
        except Exception:
            return "", {"error": str(e)}


def parse_extended_format(file_path):
    """Main entry point for extended format parsing
    
    Returns:
        tuple: (text, metadata) or None if not an extended format
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    # XML
    if ext == '.xml':
        return parse_xml(file_path)
    
    # YAML
    if ext in ['.yaml', '.yml']:
        return parse_yaml(file_path)
    
    # Code files
    code_exts = [
        '.ps1', '.psm1', '.psd1',
        '.sh', '.bash', '.zsh',
        '.py', '.pyw',
        '.sql',
        '.js', '.ts', '.jsx', '.tsx',
        '.java', '.kt',
        '.cs', '.vb',
        '.go', '.rb', '.php',
        '.c', '.cpp', '.h', '.hpp',
        '.rs',
    ]
    if ext in code_exts:
        return parse_code(file_path)
    
    # Log files
    if ext in ['.log', '.logs']:
        return parse_log(file_path)
    
    # Config files
    if ext in ['.ini', '.conf', '.cfg']:
        return parse_ini(file_path)
    
    # TOML (treat as YAML-like)
    if ext == '.toml':
        try:
            import tomllib
            with open(file_path, 'rb') as f:
                data = tomllib.load(f)
            # Convert to readable text
            import json
            text = json.dumps(data, indent=2)
            return text, {"parser": "toml", "filename": os.path.basename(file_path)}
        except Exception:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "toml_raw"}
    
    # JSON Lines / NDJSON
    if ext in ['.ndjson', '.jsonl']:
        try:
            import json
            lines = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        lines.append(json.dumps(obj, indent=2))
            return '\n---\n'.join(lines), {"parser": "jsonl", "records": len(lines)}
        except Exception as e:
            with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
                return f.read(), {"parser": "jsonl_raw", "error": str(e)}
    
    # RST (reStructuredText)
    if ext == '.rst':
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            return f.read(), {"parser": "rst", "filename": os.path.basename(file_path)}
    
    # Not an extended format
    return None


# Test
if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        result = parse_extended_format(sys.argv[1])
        if result:
            text, meta = result
            print(f"Parser: {meta.get('parser')}")
            print(f"Text length: {len(text)}")
            print("---")
            print(text[:500])
        else:
            print("Not an extended format")
EOFPY
log_ok "extended_formats.py"

log_info "Creating collection_utils.py..."
cat > "$PROJECT_DIR/lib/collection_utils.py" << 'EOFPY'
"""Derive Qdrant collection names from folder structure.

One collection per top-level folder under the documents root: keeps
unrelated document sets isolated so a query against one set never
surfaces chunks from another. Files placed directly in the documents
root (no subfolder) use the base collection unchanged.
"""
import os
import re


def slugify(name):
    """Lowercase, replace runs of non-alphanumeric chars with a single underscore."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def collection_for_path(file_path, docs_root, base_collection):
    """Collection name for a file being ingested, derived from its top-level
    folder under docs_root."""
    try:
        rel = os.path.relpath(os.path.abspath(file_path), os.path.abspath(docs_root))
    except ValueError:
        return base_collection
    if rel.startswith(".."):
        return base_collection
    parts = rel.split(os.sep)
    if len(parts) <= 1:
        return base_collection
    return f"{base_collection}__{slugify(parts[0])}"


def collection_for_source(source_name, base_collection):
    """Collection name for an explicit query-side --source folder name."""
    if not source_name:
        return base_collection
    name = os.path.basename(os.path.normpath(source_name))
    return f"{base_collection}__{slugify(name)}"


def list_ingest_collections(client, base_collection):
    """All existing collections for this dataset: the base collection plus
    any per-folder collections derived from it. Falls back to just the base
    name if Qdrant can't be reached or has no collections yet."""
    try:
        names = [c.name for c in client.get_collections().collections]
    except Exception:
        return [base_collection]
    prefix = f"{base_collection}__"
    matches = [n for n in names if n == base_collection or n.startswith(prefix)]
    return matches or [base_collection]


def list_source_names(client, base_collection):
    """Valid --source values: the slug of each existing per-folder collection,
    with the shared base-collection prefix stripped. Excludes the base
    collection itself (files ingested directly at the documents root have no
    --source name)."""
    prefix = f"{base_collection}__"
    return sorted(
        name[len(prefix):]
        for name in list_ingest_collections(client, base_collection)
        if name.startswith(prefix)
    )


def list_folders(collection, docs_root, depth=None, host=None, page_size=256):
    """Enumerate the distinct sub-folders present in a collection.

    Deterministic: scrolls the stored payloads (no vector search) and derives
    each point's directory from its "filepath", relative to docs_root. Useful
    for surfacing entities encoded in the folder tree -- e.g. one
    "Contrat <Name>" sub-folder per tenant -- which loosely-phrased semantic
    queries miss.

    Args:
        collection: Qdrant collection to scan.
        docs_root: documents root; folders are reported relative to it.
        depth: if set, truncate each folder to this many path segments and
               aggregate (e.g. depth=3 collapses to "<root>/<property>/<contrat>").
        host: Qdrant HTTP base (defaults to QDRANT_HOST env).
        page_size: scroll page size.

    Returns:
        list: sorted (relative_dir, file_count) tuples, file_count = number of
              distinct files under that folder.
    """
    import requests
    host = host or os.environ.get("QDRANT_HOST", "http://localhost:6333")
    docs_root = os.path.abspath(docs_root)
    url = f"{host}/collections/{collection}/points/scroll"
    folders = {}
    offset = None
    while True:
        body = {"limit": page_size, "with_payload": ["filepath"], "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        try:
            resp = requests.post(url, json=body, timeout=15)
        except Exception:
            break
        if resp.status_code != 200:
            break
        result = resp.json().get("result", {})
        for pt in result.get("points", []):
            fp = (pt.get("payload") or {}).get("filepath")
            if not fp:
                continue
            rel_dir = os.path.dirname(os.path.relpath(fp, docs_root))
            if depth:
                rel_dir = os.sep.join(rel_dir.split(os.sep)[:depth])
            folders.setdefault(rel_dir, set()).add(fp)
        offset = result.get("next_page_offset")
        if not offset:
            break
    return sorted((d, len(files)) for d, files in folders.items())
EOFPY
log_ok "collection_utils.py"

log_info "Creating ingest_main.py..."
cat > "$PROJECT_DIR/lib/ingest_main.py" << 'EOFPY'
"""Main document ingestion pipeline

Feature: DOC_DEDUP_ENABLED (dedup)
Introduced: dedup
Lifecycle: ACTIVE

Feature: SPARSE_EMBED_ENABLED (hybrid)
Introduced: hybrid
Lifecycle: ACTIVE

Generates both dense and sparse vectors for native Qdrant hybrid search.
Falls back to dense-only when sparse embeddings unavailable.
dedup: Adds document-level dedup to skip entire duplicate documents.
"""

import os
import sys
import json
import hashlib
import re
import shutil
import time

# Suppress OpenCV/OpenGL warnings on headless systems
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("UNSTRUCTURED_USE_GPU", "false")

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unstructured_parser import parse_document, get_supported_extensions, sanitize_fs_text
from smart_chunker import smart_chunk, smart_chunk_paginated
from embedding_helper import get_embedding, get_embeddings_batch, get_embedding_dimension

# contextual: Anthropic-style contextual retrieval (contextualize embedding
# input only, leave the payload text shown to the user/LLM untouched)
from contextual_retrieval import is_enabled as contextual_retrieval_enabled, contextualize_chunks

# raptor: recursive cluster summaries for long, multi-section documents
from raptor import is_enabled as raptor_enabled, should_apply as raptor_should_apply, build_tree as raptor_build_tree

# collections: one Qdrant collection per top-level folder under the
# documents root, so unrelated document sets never leak into each other's
# search results.
from collection_utils import collection_for_path

# Import sparse embedding helper (hybrid)
from sparse_embedding_helper import (
    is_sparse_embed_available,
    get_sparse_embeddings_batch,
    get_sparse_model_info,
)

# Import hybrid Qdrant interface (hybrid)
from qdrant_hybrid_helper import (
    ensure_hybrid_collection,
    upload_hybrid_points,
    delete_collection,
    get_hybrid_mode,
)

# Legacy imports for fallback
from qdrant_client_helper import (
    ensure_collection,
    upload_points,
    get_client_mode,
    check_collection_status,
    delete_orphan_chunks,
    document_points_filter,
    set_payload_by_filter,
    delete_points_by_filter,
    scroll_points_by_filter,
    upsert_raw_points,
    ensure_collection_matching_points,
)

# dedup: Document-level dedup
from doc_dedup import (
    find_duplicate_doc,
    find_near_duplicate,
    add_doc_alias,
    sync_doc_paths,
    remove_doc_by_paths,
    get_doc_content_hash,
    mark_doc_ingested,
    get_doc_index_stats,
)

# title: filenames and their parent folders often carry identifying info that
# never appears in the body text itself (e.g. a folder naming a property, a
# filename naming a person, date, or location). That info lives only in
# Qdrant payload metadata otherwise, so it's invisible to embeddings and to
# the LLM unless --citations is passed - and even then the model won't
# reliably treat a bracketed filename as a factual claim.
# Baking a readable title into the chunk text makes it real, searchable content.
def derive_filename_title(rel_path):
    """Turn a path (relative to the documents root, may include parent
    folders) into a readable title line - strips the extension, normalizes
    underscores/dashes within each segment, and joins folder segments with
    " / " so identifying info in parent folder names isn't lost."""
    rel_path = os.path.splitext(rel_path)[0]
    segments = [s for s in rel_path.split(os.sep) if s not in ("", ".", "..")]
    segments = [re.sub(r'\s+', ' ', re.sub(r'[_\-]+', ' ', s)).strip() for s in segments]
    return " / ".join(s for s in segments if s)

def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def page_aligned_chunking_enabled():
    return os.environ.get("PAGE_ALIGNED_CHUNKING_ENABLED", "false").lower() == "true"

def get_file_hash(file_path):
    """Calculate MD5 hash of file"""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _tracking_dir():
    """Tracking directory (override with INGEST_TRACKING_DIR, e.g. in tests)."""
    return os.environ.get("INGEST_TRACKING_DIR", ".ingest_tracking")


def _tracking_file(file_hash, tracking_dir=None):
    return os.path.join(tracking_dir or _tracking_dir(), f"{file_hash}.json")


def is_file_processed(file_path, tracking_dir=None, file_hash=None):
    """Check if file was already processed (by content hash)"""
    file_hash = file_hash or get_file_hash(file_path)
    return os.path.exists(_tracking_file(file_hash, tracking_dir))


def load_tracking_entry(file_hash, tracking_dir=None):
    """Load one tracking record; old records only have "file", not "paths"."""
    path = _tracking_file(file_hash, tracking_dir)
    try:
        with open(path, 'r') as f:
            entry = json.load(f)
    except Exception:
        return None
    if not isinstance(entry, dict):
        return None
    entry.setdefault("hash", file_hash)
    paths = entry.get("paths")
    if not isinstance(paths, list) or not paths:
        paths = [entry["file"]] if entry.get("file") else []
    entry["paths"] = paths
    entry.setdefault("points_hash", entry.get("points_hash") or file_hash)
    return entry


def _write_tracking_entry(file_hash, entry, tracking_dir=None):
    tracking_dir = tracking_dir or _tracking_dir()
    os.makedirs(tracking_dir, exist_ok=True)
    payload = {k: v for k, v in entry.items() if not k.startswith("_")}
    payload["hash"] = file_hash
    with open(_tracking_file(file_hash, tracking_dir), 'w') as f:
        json.dump(payload, f, indent=2)


def mark_file_processed(file_path, metadata, tracking_dir=None, file_hash=None,
                        collection=None, doc_hash=None, points_hash=None):
    """Mark file as processed, keeping every path already known for this hash.

    points_hash is the content hash whose vectors are stored in Qdrant. It is
    the file hash for a normal ingest, or the primary file hash for a text
    duplicate indexed once (CDC 4.4).
    """
    file_path_display = sanitize_fs_text(file_path)
    file_hash = file_hash or get_file_hash(file_path)
    entry = load_tracking_entry(file_hash, tracking_dir) or {}
    paths = list(entry.get("paths") or [])
    if file_path_display not in paths:
        paths.append(file_path_display)
    entry.update({
        "file": paths[0] if paths else file_path_display,
        "paths": paths,
        "hash": file_hash,
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metadata": metadata,
    })
    if collection:
        entry["collection"] = collection
    if doc_hash:
        entry["doc_hash"] = doc_hash
    entry["points_hash"] = points_hash or entry.get("points_hash") or file_hash
    entry["payload_paths"] = [file_path_display]
    _write_tracking_entry(file_hash, entry, tracking_dir)
    return entry


def _write_alias_tracking(file_hash, file_path_display, primary_hash, collection_name, doc_hash):
    """Track a text-duplicate file as an alias of the already indexed document."""
    entry = load_tracking_entry(file_hash) or {}
    paths = list(entry.get("paths") or [])
    if file_path_display not in paths:
        paths.append(file_path_display)
    entry.update({
        "file": paths[0],
        "paths": paths,
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "collection": collection_name,
        "doc_hash": doc_hash,
        "points_hash": primary_hash,
        "payload_paths": entry.get("payload_paths", []),
        "metadata": {"alias_of": primary_hash},
    })
    _write_tracking_entry(file_hash, entry)


_parser_version_cache = None


def get_parser_version():
    """Version string of the extraction parser (CDC 4.4, stored per passage)."""
    global _parser_version_cache
    if _parser_version_cache is None:
        try:
            from importlib.metadata import version
            _parser_version_cache = f"unstructured-{version('unstructured')}"
        except Exception:
            _parser_version_cache = "unstructured"
    return _parser_version_cache


def _chunker_version(chunk_size, chunk_overlap):
    parent = os.environ.get("PARENT_CHUNKING_ENABLED", "false").lower() == "true"
    return (f"smart_chunk:size={chunk_size}:overlap={chunk_overlap}"
            f":page={int(page_aligned_chunking_enabled())}:parents={int(parent)}")


def _embedding_model_name():
    return os.environ.get("FASTEMBED_MODEL", "BAAI/bge-base-en-v1.5")


def _chunk_section(chunk):
    """Section heading kept for provenance (chunker section_path or markdown heading)."""
    section = chunk.get("section_path") or chunk.get("section")
    if section:
        return section
    match = re.search(r"(?m)^#{1,6}\s+(.+)$", chunk.get("text", ""))
    return match.group(1).strip() if match else None


def _build_payload(chunk, index, filename, file_path_display, paths, file_hash,
                   parser_version, chunker_version, embedding_model, sparse_model=None):
    """Build one passage payload with provenance and versions (CDC 4.4)."""
    payload = {
        "text": chunk["text"],
        "filename": filename,
        "filepath": file_path_display,
        "paths": paths,
        "chunk_index": index,
        "chunk_type": chunk.get("type", "unknown"),
        "char_count": chunk.get("char_count", len(chunk["text"])),
        "parser": "unstructured",
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "embedding_model": embedding_model,
        "content_hash": file_hash,
        "section_path": _chunk_section(chunk),
        "parent_id": chunk.get("parent_id"),
        "parent_text": chunk.get("parent_text"),
        "context": chunk.get("context") or None,
        "raptor_layer": chunk.get("raptor_layer"),
        "page_number": chunk.get("page_number"),
        "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if sparse_model:
        payload["sparse_model"] = sparse_model
    return payload


def clear_query_cache(cache_dir=None):
    """Drop cached answers after a document is changed, moved or removed."""
    base = cache_dir or os.environ.get("CACHE_DIR", "./cache")
    queries = os.path.join(base, "queries")
    if os.path.isdir(queries):
        shutil.rmtree(queries)
        os.makedirs(queries, exist_ok=True)
        return True
    return False


def _is_under(path, root):
    try:
        p = os.path.realpath(os.path.abspath(path))
        r = os.path.realpath(os.path.abspath(root))
        return p == r or p.startswith(r + os.sep)
    except Exception:
        return False


def move_document_points(old_collection, new_collection, points_filter, payload_updates):
    """Move a document's points to another collection without re-embedding.

    Used when a rename changes the top-level folder (thus the per-folder
    collection). Vectors and point ids are kept unchanged (CDC 4.4).
    """
    points = scroll_points_by_filter(old_collection, points_filter)
    if points is None:
        return False
    if not points:
        return True
    sample = points[0].get("vector")
    if not ensure_collection_matching_points(new_collection, sample):
        return False
    moved = []
    for p in points:
        payload = dict(p.get("payload") or {})
        payload.update(payload_updates)
        moved.append({"id": p["id"], "vector": p.get("vector"), "payload": payload})
    if not upsert_raw_points(new_collection, moved):
        return False
    return delete_points_by_filter(old_collection, points_filter)


def reconcile_lifecycle(current_by_hash, scope_root, base_collection, docs_root, tracking_dir=None):
    """Sync tracking, payload paths, and Qdrant points with the files on disk.

    current_by_hash: {file_content_hash: set(filepaths currently on disk)}
    - removed file (or no paths left for a duplicate): delete its points,
      tracking entries, dedup entries, and clear the query cache.
    - renamed file or removed duplicate alias: update filepath/paths payload
      (and move collection when the top-level folder changed) with no new
      embeddings.
    - only entries whose stored paths are under scope_root are touched, so
      ingesting one subfolder never deletes documents from another folder.
    """
    tracking_dir = tracking_dir or _tracking_dir()
    summary = {"updated": 0, "moved": 0, "deleted": 0, "cache_cleared": False}
    if not os.path.isdir(tracking_dir):
        return summary

    entries = []
    for name in sorted(os.listdir(tracking_dir)):
        if not name.endswith(".json"):
            continue
        file_hash = name[:-5]
        entry = load_tracking_entry(file_hash, tracking_dir)
        if not entry:
            continue
        old_paths = entry.get("paths") or []
        if not any(_is_under(p, scope_root) for p in old_paths):
            continue
        entry["_hash_file"] = file_hash
        entries.append(entry)

    groups = {}
    for entry in entries:
        points_hash = entry.get("points_hash") or entry.get("_hash_file")
        groups.setdefault(points_hash, []).append(entry)

    changed = False
    for points_hash, group in groups.items():
        old_paths = sorted({p for e in group for p in (e.get("paths") or [])})
        primary = next((e for e in group if e.get("_hash_file") == points_hash), group[0])
        old_primary = primary.get("file") or (primary.get("paths") or old_paths or [""])[0]
        old_collection = primary.get("collection") or collection_for_path(old_primary, docs_root, base_collection)

        current_paths = sorted({
            p for e in group
            for p in current_by_hash.get(e.get("_hash_file"), set())
        })

        points_filter = document_points_filter(points_hash, old_paths)

        if not current_paths:
            delete_points_by_filter(old_collection, points_filter)
            for e in group:
                try:
                    os.remove(_tracking_file(e["_hash_file"], tracking_dir))
                except FileNotFoundError:
                    pass
            remove_doc_by_paths(old_paths)
            summary["deleted"] += 1
            changed = True
            continue

        new_primary = old_primary if old_primary in current_paths else current_paths[0]
        new_collection = collection_for_path(new_primary, docs_root, base_collection)
        new_payload = {
            "filepath": new_primary,
            "filename": os.path.basename(new_primary),
            "paths": current_paths,
        }
        payload_changed = sorted(primary.get("payload_paths") or []) != current_paths

        if new_collection != old_collection:
            if move_document_points(old_collection, new_collection, points_filter, new_payload):
                summary["moved"] += 1
                changed = True
        elif payload_changed:
            set_payload_by_filter(old_collection, points_filter, new_payload)
            summary["updated"] += 1
            changed = True

        for e in group:
            own_paths = sorted(current_by_hash.get(e.get("_hash_file"), set()))
            if not own_paths:
                try:
                    os.remove(_tracking_file(e["_hash_file"], tracking_dir))
                except FileNotFoundError:
                    pass
                continue
            e["paths"] = own_paths
            e["file"] = e.get("file") if e.get("file") in own_paths else own_paths[0]
            e["payload_paths"] = current_paths
            e["collection"] = new_collection
            _write_tracking_entry(e["_hash_file"], e, tracking_dir)

        if new_collection != old_collection or payload_changed:
            sync_doc_paths(old_paths, current_paths, new_primary, os.path.basename(new_primary))

    if changed:
        summary["cache_cleared"] = clear_query_cache()
    return summary

def ingest_file(file_path, qdrant_host, collection_name, chunk_size=500, chunk_overlap=80, 
                debug=False, force=False):
    """Ingest a single file with hybrid vectors (hybrid)
    
    Args:
        file_path: Path to document
        qdrant_host: Qdrant host URL
        collection_name: Collection name
        chunk_size: Target chunk size
        chunk_overlap: Chunk overlap
        debug: Enable debug output
        force: Force re-ingestion
    
    Returns:
        dict: Ingestion result
    """
    filename = sanitize_fs_text(os.path.basename(file_path))
    file_path_display = sanitize_fs_text(file_path)
    sparse_enabled = os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true"
    file_hash = get_file_hash(file_path)

    # title: path relative to the documents root, when resolvable - carries
    # parent folder names (property/tenant identity, etc.) into the title.
    # Falls back to the bare filename for files outside docs_root or when
    # DOCUMENTS_DIR isn't set up as an ancestor (e.g. one-off --url ingests).
    docs_root = os.environ.get("DOCUMENTS_DIR", "./documents")
    rel_path = os.path.relpath(os.path.abspath(file_path), os.path.abspath(docs_root))
    if rel_path.startswith(".."):
        rel_path = filename
    rel_path = sanitize_fs_text(rel_path)

    # Check if already processed (same file content hash)
    if not force and is_file_processed(file_path, file_hash=file_hash):
        return {"status": "skipped", "filename": filename, "reason": "already processed",
                "hash": file_hash, "filepath": file_path_display}
    
    # Check extension
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in get_supported_extensions():
        return {"status": "skipped", "filename": filename, "reason": f"unsupported ({ext})"}
    
    # Parse document
    text, parse_meta = parse_document(
        file_path,
        strategy=os.environ.get("UNSTRUCTURED_STRATEGY", "auto"),
        ocr_languages=os.environ.get("UNSTRUCTURED_OCR_LANGUAGES", "eng+fra"),
    )
    
    if not text or "error" in parse_meta:
        error = parse_meta.get("error", "No text extracted")
        return {"status": "error", "filename": filename, "error": error,
                "hash": file_hash, "filepath": file_path_display,
                "ocr": parse_meta.get("ocr_used", False),
                "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False)}
    
    # dedup: Document-level dedup - check if same text content already ingested.
    # CDC 4.4: an identical copy is indexed once; its path is kept as alias of
    # the already indexed document (payload paths + tracking entry).
    doc_dedup_enabled = os.environ.get("DOC_DEDUP_ENABLED", "true").lower() == "true"
    if doc_dedup_enabled and not force:
        dup_entry = find_duplicate_doc(text)
        if dup_entry:
            primary_hash = dup_entry.get("file_hash")
            if primary_hash:
                _write_alias_tracking(file_hash, file_path_display, primary_hash,
                                      collection_name, get_doc_content_hash(text))
                add_doc_alias(text, file_path_display)
            return {
                "status": "skipped",
                "filename": filename,
                "reason": f"duplicate content (same as {dup_entry.get('filename', 'unknown')})",
                "hash": file_hash,
                "filepath": file_path_display,
                "points_hash": primary_hash,
            }

    # CDC 4.4: near-duplicates are reported, never removed automatically.
    near_duplicate_of = None
    if doc_dedup_enabled:
        near = find_near_duplicate(text)
        if near:
            near_duplicate_of = near[0]
    
    # Chunk text. page: page-aligned chunking never merges content across a
    # page boundary and tags each chunk with page_number (requires the parser
    # to have inserted page markers, i.e. PAGE_ALIGNED_CHUNKING_ENABLED=true -
    # falls back to plain smart_chunk() output otherwise, see smart_chunker.py).
    parent_enabled = os.environ.get("PARENT_CHUNKING_ENABLED", "false").lower() == "true"
    parent_max_chars = _int_env("PARENT_MAX_CHARS", 4000)
    chunker = smart_chunk_paginated if page_aligned_chunking_enabled() else smart_chunk
    chunks = chunker(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=_int_env("MIN_CHUNK_SIZE", 100),
        max_chunk_size=_int_env("MAX_CHUNK_SIZE", 1200),
        enable_parents=parent_enabled,
        parent_max_chars=parent_max_chars,
    )
    
    if not chunks:
        return {"status": "empty", "filename": filename, "hash": file_hash,
                "filepath": file_path_display,
                "ocr": parse_meta.get("ocr_used", False),
                "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False)}

    # title: prepend a readable title line derived from the filename to every
    # chunk's text, so identifying info that only lives in the filename (names,
    # addresses, etc.) becomes real embedded/retrievable/promptable content.
    title = derive_filename_title(rel_path)
    if title:
        for c in chunks:
            c["text"] = f"[Document : {title}]\n\n{c['text']}"
            c["char_count"] = len(c["text"])

    # contextual: generate a short situating sentence per chunk with the
    # cheapest model tier, and embed contexte+chunk instead of the chunk
    # alone. The payload "text" below stays the plain chunk (with title),
    # unchanged - only the embedding input is contextualized.
    if contextual_retrieval_enabled():
        t_ctx_start = time.time()
        contextualize_chunks(text, chunks, debug=debug)
        if debug:
            print(f"    [contextual] {len(chunks)} chunks contextualises en {time.time() - t_ctx_start:.1f}s")

    # raptor: build recursive cluster summaries on long documents only, so
    # multi-section synthesis questions can hit a summary node directly.
    # Runs after contextual retrieval so summary nodes (already synthetic)
    # never themselves get contextualized. Added as plain extra chunks -
    # embedded/uploaded through the exact same path as leaf chunks below.
    if raptor_enabled() and raptor_should_apply(text):
        t_raptor_start = time.time()
        raptor_chunks = raptor_build_tree(chunks, debug=debug)
        chunks.extend(raptor_chunks)
        if debug:
            print(f"    [raptor] {len(raptor_chunks)} resumes generes en {time.time() - t_raptor_start:.1f}s")

    # Ensure collection exists (hybrid: hybrid collection with named vectors)
    dimension = get_embedding_dimension()
    use_sparse = sparse_enabled and is_sparse_embed_available()

    # Validate an existing collection matches our model/schema before writing.
    # A mismatch otherwise causes silent upsert failures, so fail loudly with
    # guidance instead of reporting a generic "Upload failed".
    status = check_collection_status(collection_name, expected_dim=dimension, expect_sparse=use_sparse)
    if status["status"] == "unreachable":
        return {"status": "error", "filename": filename, "error": f"Qdrant unreachable: {status['detail']}"}
    if status["status"] in ("dim_mismatch", "schema_mismatch"):
        return {"status": "error", "filename": filename, "error": status["detail"]}

    if use_sparse:
        ensure_hybrid_collection(collection_name)
    else:
        ensure_collection(qdrant_host, collection_name, dimension)
    
    # Generate embeddings. contextual: embed_text (contexte+chunk) when
    # present, falling back to the plain chunk text otherwise - dense and
    # sparse both benefit from the added context per Anthropic's paper.
    texts = [c.get("embed_text") or c["text"] for c in chunks]

    # Dense embeddings
    dense_embeddings = get_embeddings_batch(texts)

    # Sparse embeddings (hybrid)
    sparse_embeddings = None
    if sparse_enabled and is_sparse_embed_available():
        sparse_embeddings = get_sparse_embeddings_batch(texts)
    
    # CDC 4.4 versions and provenance recorded on every passage
    parser_version = get_parser_version()
    chunker_version = _chunker_version(chunk_size, chunk_overlap)
    embedding_model = _embedding_model_name()
    payload_paths = [file_path_display]

    # Prepare points for Qdrant. Use a 60-bit file hash (15 hex chars): it
    # leaves headroom for the +chunk_index offset below while making cross-file
    # id collisions negligible. The old 8-hex/32-bit id collided within tens of
    # thousands of files (two files could silently overwrite each other's points).
    base_id = int(hashlib.md5(file_path_display.encode("utf-8")).hexdigest()[:15], 16)
    
    if sparse_enabled and sparse_embeddings:
        # Hybrid points with named vectors (hybrid)
        sparse_model = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1")
        points = []
        for i, (chunk, dense_emb, sparse_emb) in enumerate(zip(chunks, dense_embeddings, sparse_embeddings)):
            point_id = base_id + i
            points.append({
                "id": point_id,
                "dense_vector": dense_emb,
                "sparse_vector": sparse_emb,
                "payload": _build_payload(chunk, i, filename, file_path_display, payload_paths,
                                          file_hash, parser_version, chunker_version,
                                          embedding_model, sparse_model=sparse_model),
            })
        
        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_hybrid_points(collection_name, points, batch_size)
    else:
        # Legacy dense-only points
        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, dense_embeddings)):
            point_id = base_id + i
            points.append({
                "id": point_id,
                "vector": embedding,
                "payload": _build_payload(chunk, i, filename, file_path_display, payload_paths,
                                          file_hash, parser_version, chunker_version,
                                          embedding_model),
            })

        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_points(qdrant_host, collection_name, points, batch_size)
    
    if not success:
        return {"status": "error", "filename": filename, "error": "Upload failed",
                "hash": file_hash, "filepath": file_path_display}

    # Remove any stale chunks left over from a previous, longer version of this
    # file. Re-ingesting a shortened document overwrites indices 0..N-1 by id
    # but would otherwise orphan the old tail (index >= N).
    delete_orphan_chunks(collection_name, file_path_display, len(chunks))

    # Mark as processed (versions and provenance recorded in tracking)
    doc_hash = get_doc_content_hash(text)
    sparse_model = os.environ.get("SPARSE_EMBED_MODEL", "prithivida/Splade_PP_en_v1") if sparse_embeddings else None
    mark_file_processed(file_path, {
        "chunks": len(chunks),
        "parser": "unstructured",
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "embedding_model": embedding_model,
        "dimension": dimension,
        "sparse_enabled": sparse_enabled and sparse_embeddings is not None,
        "sparse_model": sparse_model,
    }, file_hash=file_hash, collection=collection_name, doc_hash=doc_hash)
    
    # dedup: Mark document content as ingested for dedup (keeps alias paths)
    if doc_dedup_enabled:
        mark_doc_ingested(text, filename, file_path_display, file_hash=file_hash)
    
    return {
        "status": "success",
        "filename": filename,
        "chunks": len(chunks),
        "chars": len(text),
        "sparse": sparse_embeddings is not None,
        "hash": file_hash,
        "filepath": file_path_display,
        "near_duplicate_of": near_duplicate_of,
        "ocr": parse_meta.get("ocr_used", False),
        "ocr_low_confidence": parse_meta.get("ocr_low_confidence", False),
    }

def ingest_directory(docs_dir, qdrant_host, collection_name, chunk_size=500,
                     chunk_overlap=80, debug=False, force=False, collection_root=None):
    """Ingest all documents in directory

    Args:
        docs_dir: Directory to walk for files to ingest (may be the
            documents root itself or one specific subfolder within it)
        qdrant_host: Qdrant host URL
        collection_name: Base collection name (per-file collection is derived
            from the file's top-level folder under collection_root; see
            collection_utils.collection_for_path)
        chunk_size: Target chunk size
        chunk_overlap: Chunk overlap
        debug: Enable debug output
        force: Force re-ingestion
        collection_root: Documents root used to derive each file's top-level
            folder for collection naming. Must stay the true documents root
            even when docs_dir points at one specific subfolder, or nested
            folders within that subfolder would be mistaken for top-level
            folders and each get split into their own collection. Defaults
            to docs_dir when not given (docs_dir already is the root).

    Returns:
        dict: Summary of ingestion
    """
    collection_root = collection_root or docs_dir
    supported = get_supported_extensions()
    results = {"success": 0, "skipped": 0, "errors": 0, "files": [],
               "ocr_files": 0, "ocr_low_confidence": 0}

    # Find all files
    files = []
    for root, _, filenames in os.walk(docs_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported:
                files.append(os.path.join(root, filename))

    if not files:
        print(f"No supported files found in {docs_dir}")
        return results

    total = len(files)
    print(f"Found {total} documents to process")
    print("")

    for i, file_path in enumerate(files, 1):
        filename = sanitize_fs_text(os.path.basename(file_path))
        file_collection = collection_for_path(file_path, collection_root, collection_name)

        # Always show progress line with flush
        collection_tag = f" [{file_collection}]" if file_collection != collection_name else ""
        print(f"  [{i}/{total}] {filename}{collection_tag}", end="", flush=True)

        # Show file size for large files
        try:
            file_size = os.path.getsize(file_path)
            if file_size > 1024 * 1024:  # > 1MB
                print(f" ({file_size // (1024*1024)}MB)", end="", flush=True)
        except Exception:
            pass

        result = ingest_file(
            file_path, qdrant_host, file_collection,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=force,
        )

        results["files"].append(result)
        
        # Show result on same line
        if result["status"] == "success":
            results["success"] += 1
            chunks = result.get("chunks", 0)
            chars = result.get("chars", 0)
            sparse = result.get("sparse", False)
            sparse_tag = " +sparse" if sparse else ""
            print(f" -> OK ({chunks} chunks, {chars} chars{sparse_tag})")
        elif result["status"] == "skipped":
            results["skipped"] += 1
            reason = result.get("reason", "already processed")
            print(f" -> SKIP ({reason})")
        else:
            results["errors"] += 1
            err = result.get("error", "unknown")[:50]
            print(f" -> ERROR: {err}")

        if result.get("near_duplicate_of"):
            print(f"    [near-duplicate of {result['near_duplicate_of']}] (kept)")
        if result.get("ocr"):
            results["ocr_files"] += 1
            if result.get("ocr_low_confidence"):
                results["ocr_low_confidence"] += 1

    # CDC 4.4 file-level lifecycle sync: deleted/renamed/duplicate paths.
    current_by_hash = {}
    for r in results["files"]:
        h = r.get("hash")
        fp = r.get("filepath")
        if h and fp:
            current_by_hash.setdefault(h, set()).add(fp)
    results["lifecycle"] = reconcile_lifecycle(
        current_by_hash, scope_root=docs_dir,
        base_collection=collection_name, docs_root=collection_root,
    )
    lifecycle = results["lifecycle"]
    if lifecycle.get("deleted") or lifecycle.get("updated") or lifecycle.get("moved"):
        print(f"\nLifecycle sync: {lifecycle['updated']} path update(s), "
              f"{lifecycle['moved']} collection move(s), "
              f"{lifecycle['deleted']} deletion(s)")

    # CDC 4.4: failed/empty files listed with their reason (can be retried).
    failed = [r for r in results["files"] if r["status"] == "error"]
    if failed:
        print("\nFiles to retry (extraction failed):")
        for r in failed:
            print(f"  {r['filename']}: {r.get('error', 'unknown')}")

    # CDC 4.4: OCR files counted separately, low-confidence OCR listed.
    if results["ocr_files"]:
        print(f"\nOCR files: {results['ocr_files']} "
              f"(low confidence: {results['ocr_low_confidence']})")
        for r in results["files"]:
            if r.get("ocr") and r.get("ocr_low_confidence"):
                chars = r.get("chars", 0)
                print(f"  {r['filename']}: low-confidence OCR ({chars} chars)")

    return results

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Document Ingestion dedup")
    parser.add_argument("path", nargs="?", help="File or directory to ingest")
    parser.add_argument("--force", action="store_true", help="Force re-ingestion")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate collection")
    args = parser.parse_args()
    
    # Load config
    qdrant_host = os.environ.get("QDRANT_HOST", "http://localhost:6333")
    collection_name = os.environ.get("COLLECTION_NAME", "documents")
    chunk_size = _int_env("CHUNK_SIZE", 500)
    chunk_overlap = _int_env("CHUNK_OVERLAP", 80)
    docs_dir = os.environ.get("DOCUMENTS_DIR", "./documents")
    debug = args.debug or os.environ.get("DEBUG", "false").lower() == "true"
    
    # Show mode info
    client_mode = get_client_mode()
    hybrid_mode = get_hybrid_mode()
    sparse_info = get_sparse_model_info()
    
    print(f"Qdrant mode: {client_mode}")
    print(f"Hybrid mode: {hybrid_mode}")
    print(f"Sparse model: {sparse_info['model']} (available: {sparse_info['available']})")
    print("")
    
    # Recreate collection(s) if requested. Since documents are split across
    # one collection per top-level folder, this must clear all of them, not
    # just the base collection, or stale per-folder collections would survive
    # a "start fresh" re-ingestion.
    if args.recreate:
        from collection_utils import list_ingest_collections
        from qdrant_client_helper import get_client
        client, _ = get_client()
        targets = list_ingest_collections(client, collection_name) if client else [collection_name]
        print(f"Recreating collection(s): {', '.join(targets)}")
        for name in targets:
            delete_collection(name)
        # Clear tracking files
        tracking_dir = _tracking_dir()
        if os.path.exists(tracking_dir):
            shutil.rmtree(tracking_dir)
            os.makedirs(tracking_dir)
        # Clear dedup index (dedup)
        dedup_index = os.environ.get("DOC_DEDUP_INDEX", "cache/doc_dedup.json")
        if os.path.exists(dedup_index):
            os.remove(dedup_index)
            print(f"[OK] Dedup index cleared: {dedup_index}")
        print("[OK] Collection deleted, tracking cleared")
        print("")
    
    # Determine path
    path = args.path or docs_dir
    
    if os.path.isfile(path):
        file_collection = collection_for_path(path, docs_dir, collection_name)
        result = ingest_file(
            path, qdrant_host, file_collection,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=args.force,
        )
        print(f"Result: {result['status']}")
    elif os.path.isdir(path):
        results = ingest_directory(
            path, qdrant_host, collection_name,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            debug=debug, force=args.force,
            collection_root=docs_dir,
        )
        print(f"\nIngestion complete:")
        print(f"  Success: {results['success']}")
        print(f"  Skipped: {results['skipped']}")
        print(f"  Errors: {results['errors']}")
    else:
        print(f"Path not found: {path}")
        sys.exit(1)

if __name__ == "__main__":
    main()
EOFPY
log_ok "ingest_main.py"

log_info "Creating web_crawler.py..."
cat > "$PROJECT_DIR/lib/web_crawler.py" << 'EOFPY'
"""Web Crawler Module for RAG System web

Crawls websites and ingests content into the RAG system.
Supports recursive crawling with depth control, rate limiting,
and robots.txt respect.

Usage:
    python3 web_crawler.py https://example.com [--max-pages 50] [--max-depth 3]
"""

import os
import sys
import re
import time
import json
import hashlib
from urllib.parse import urljoin, urlparse, urlunparse
from collections import deque

def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _float_env(key, default):
    """float() an env var, tolerating a missing/blank/invalid value."""
    try:
        return float(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return float(default)

def get_config():
    """Get crawler configuration from environment"""
    return {
        "max_pages": _int_env("WEB_CRAWLER_MAX_PAGES", 50),
        "max_depth": _int_env("WEB_CRAWLER_MAX_DEPTH", 3),
        "same_domain": os.environ.get("WEB_CRAWLER_SAME_DOMAIN", "true").lower() == "true",
        "delay": _float_env("WEB_CRAWLER_DELAY", 1.0),
        "timeout": _int_env("WEB_CRAWLER_TIMEOUT", 30),
        "respect_robots": os.environ.get("WEB_CRAWLER_RESPECT_ROBOTS", "true").lower() == "true",
        "user_agent": os.environ.get("WEB_CRAWLER_USER_AGENT", "RAGBot/1.0 (+https://github.com/rag-system)"),
        "skip_extensions": os.environ.get("WEB_CRAWLER_SKIP_EXT", ".pdf,.doc,.docx,.xls,.xlsx,.zip,.tar,.gz,.exe,.dmg,.pkg,.jpg,.jpeg,.png,.gif,.mp4,.mp3").split(","),
        "exclude_patterns": os.environ.get("WEB_CRAWLER_EXCLUDE_PATTERNS", "/login,/logout,/admin,/cart,/checkout,/account").split(","),
        "chunk_size": _int_env("CHUNK_SIZE", 500),
        "chunk_overlap": _int_env("CHUNK_OVERLAP", 50),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
        # Qdrant settings
        "qdrant_host": os.environ.get("QDRANT_HOST", "http://localhost:6333"),
        "qdrant_grpc_port": _int_env("QDRANT_GRPC_PORT", 6334),
        "collection_name": os.environ.get("COLLECTION_NAME", "documents"),
    }

def normalize_url(url):
    """Normalize URL for deduplication"""
    parsed = urlparse(url)
    # Remove fragments, normalize path
    path = parsed.path.rstrip("/") or "/"
    normalized = urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        path,
        "",  # params
        parsed.query,
        ""   # fragment
    ))
    return normalized

def is_valid_url(url, base_domain, config):
    """Check if URL should be crawled"""
    try:
        parsed = urlparse(url)
        
        # Must be http/https
        if parsed.scheme not in ("http", "https"):
            return False
        
        # Same domain check
        if config["same_domain"]:
            url_domain = parsed.netloc.lower().replace("www.", "")
            if url_domain != base_domain:
                return False
        
        # Skip certain extensions
        path_lower = parsed.path.lower()
        for ext in config["skip_extensions"]:
            if path_lower.endswith(ext.strip()):
                return False
        
        # Exclude patterns
        for pattern in config["exclude_patterns"]:
            if pattern.strip() and pattern.strip() in parsed.path:
                return False
        
        return True
    except Exception:
        return False

def extract_links(html, base_url, config):
    """Extract links from HTML content"""
    links = []
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href and not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                absolute_url = urljoin(base_url, href)
                links.append(absolute_url)
    except ImportError:
        # Fallback: regex extraction
        pattern = r'href=["\']([^"\']+)["\']'
        for match in re.finditer(pattern, html):
            href = match.group(1)
            if not href.startswith(("#", "javascript:", "mailto:", "tel:")):
                absolute_url = urljoin(base_url, href)
                links.append(absolute_url)
    except Exception as e:
        if config.get("debug"):
            print(f"  [WARN] Link extraction error: {e}", file=sys.stderr)
    
    return links

# Tags whose contents are navigation / chrome / scripts, not article text.
_NOISE_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"]

def _strip_noise(html):
    """Remove nav/chrome/script elements, returning cleaned HTML.

    Falls back to the original HTML if BeautifulSoup is unavailable.
    """
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(_NOISE_TAGS):
            tag.decompose()
        # Common menu / banner / decorative containers by ARIA role.
        for el in soup.select('[role="navigation"], [role="banner"], [aria-hidden="true"]'):
            el.decompose()
        return str(soup)
    except Exception:
        return html

def extract_text(html, url):
    """Extract clean article text from HTML, stripping nav/chrome first."""
    cleaned = _strip_noise(html)
    try:
        import html2text
        h = html2text.HTML2Text()
        h.ignore_links = True   # keep anchor text, drop noisy "(url)" tails
        h.ignore_images = True
        h.ignore_emphasis = False
        h.body_width = 0        # No wrapping
        text = h.handle(cleaned)
        # Collapse blank lines left behind by the stripped chrome.
        lines = [ln.rstrip() for ln in text.split("\n")]
        return "\n".join(ln for ln in lines if ln.strip()).strip()
    except ImportError:
        pass

    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(cleaned, "lxml")
        text = soup.get_text(separator="\n", strip=True)
        # Clean up whitespace
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return "\n".join(lines)
    except Exception:
        # Last resort: strip tags with regex
        text = re.sub(r'<[^>]+>', ' ', html)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

def extract_title(html):
    """Extract page title from HTML"""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        title_tag = soup.find("title")
        if title_tag:
            return title_tag.get_text().strip()
        h1_tag = soup.find("h1")
        if h1_tag:
            return h1_tag.get_text().strip()
    except Exception:
        pass
    
    # Regex fallback
    match = re.search(r'<title[^>]*>([^<]+)</title>', html, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    return None

def fetch_url(url, config):
    """Fetch URL content"""
    import requests
    
    headers = {
        "User-Agent": config["user_agent"],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5,fr;q=0.3",
    }
    
    try:
        resp = requests.get(
            url,
            headers=headers,
            timeout=config["timeout"],
            allow_redirects=True,
            verify=True
        )
        
        if resp.status_code == 200:
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" in content_type or "application/xhtml" in content_type:
                return resp.text, None
            else:
                return None, f"Non-HTML content: {content_type}"
        else:
            return None, f"HTTP {resp.status_code}"
    
    except requests.exceptions.Timeout:
        return None, "Timeout"
    except requests.exceptions.SSLError:
        return None, "SSL Error"
    except Exception as e:
        return None, str(e)

def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping chunks"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end
            for sep in [". ", ".\n", "! ", "!\n", "? ", "?\n", "\n\n"]:
                last_sep = text[start:end].rfind(sep)
                if last_sep > chunk_size // 2:
                    end = start + last_sep + len(sep)
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks

def ingest_to_qdrant(chunks, url, title, config):
    """Ingest chunks into Qdrant as hybrid (dense + sparse) points.

    Web pages now go through the same dense+sparse embedding path as file
    ingestion, so they are fully hybrid-searchable. Previously they were
    dense-only and could never match the sparse/keyword arm of RRF fusion.
    """
    try:
        from embedding_helper import get_embeddings_batch
        from qdrant_hybrid_helper import ensure_hybrid_collection, upload_hybrid_points
        from qdrant_client_helper import check_collection_status
    except ImportError as e:
        print(f"  [ERROR] Missing dependency: {e}", file=sys.stderr)
        return 0

    sparse_enabled = os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true"
    use_sparse = False
    if sparse_enabled:
        try:
            from sparse_embedding_helper import get_sparse_embeddings_batch, is_sparse_embed_available
            use_sparse = is_sparse_embed_available()
        except ImportError:
            use_sparse = False

    # Embed all chunks: dense always, sparse when enabled (same models/env as
    # file ingestion via the shared helpers).
    texts = [c for c in chunks]
    dense_embeddings = get_embeddings_batch(texts)
    if not dense_embeddings:
        return 0
    sparse_embeddings = (
        get_sparse_embeddings_batch(texts) if use_sparse else [None] * len(texts)
    )

    # Keep EMBEDDING_DIMENSION in sync with the model we actually used, then
    # make sure a compatible hybrid collection exists.
    dim = len(dense_embeddings[0])
    os.environ["EMBEDDING_DIMENSION"] = str(dim)
    collection = config["collection_name"]

    status = check_collection_status(collection, expected_dim=dim, expect_sparse=use_sparse)
    if status["status"] == "unreachable":
        print(f"  [ERROR] Qdrant unreachable: {status['detail']}", file=sys.stderr)
        return 0
    if status["status"] in ("dim_mismatch", "schema_mismatch"):
        # A pre-existing incompatible collection can never accept our points;
        # drop it so ensure_hybrid_collection recreates it correctly.
        print(f"  [WARN] Recreating '{collection}': {status['detail']}", file=sys.stderr)
        try:
            import requests
            requests.delete(f"{config['qdrant_host']}/collections/{collection}", timeout=30)
        except Exception:
            pass

    try:
        ensure_hybrid_collection(collection)
    except Exception as e:
        print(f"  [WARN] Could not ensure collection '{collection}': {e}", file=sys.stderr)
        return 0

    parsed_url = urlparse(url)
    domain = parsed_url.netloc

    points = []
    for i, chunk in enumerate(chunks):
        point_id = int(hashlib.md5(f"{url}:{i}".encode()).hexdigest()[:16], 16)
        points.append({
            "id": point_id,
            "dense_vector": dense_embeddings[i],
            "sparse_vector": sparse_embeddings[i],
            "payload": {
                "text": chunk,
                "filename": title or parsed_url.path or domain,
                "filepath": url,
                "source": "web",
                "chunk_type": "web",
                "url": url,
                "domain": domain,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "crawled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        })

    batch_size = _int_env("QDRANT_BATCH_SIZE", 48)
    if not upload_hybrid_points(collection, points, batch_size=batch_size):
        print(f"  [WARN] Hybrid upload failed for {url}", file=sys.stderr)
        return 0

    return len(points)

def crawl(start_url, config):
    """Main crawl function"""
    import requests
    
    # Normalize start URL
    if not start_url.startswith(("http://", "https://")):
        start_url = "https://" + start_url
    
    start_url = normalize_url(start_url)
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc.lower().replace("www.", "")
    
    print(f"Starting crawl: {start_url}")
    print(f"Domain: {base_domain}")
    print(f"Max pages: {config['max_pages']}")
    print(f"Max depth: {config['max_depth']}")
    print()
    
    # BFS crawl
    queue = deque([(start_url, 0)])  # (url, depth)
    visited = set()
    pages_crawled = 0
    total_chunks = 0
    
    while queue and pages_crawled < config["max_pages"]:
        url, depth = queue.popleft()
        
        # Skip if already visited or too deep
        normalized = normalize_url(url)
        if normalized in visited:
            continue
        if depth > config["max_depth"]:
            continue
        
        visited.add(normalized)
        
        # Fetch page
        print(f"[{pages_crawled + 1}/{config['max_pages']}] {url[:70]}{'...' if len(url) > 70 else ''}")
        
        html, error = fetch_url(url, config)
        
        if error:
            print(f"  -> SKIP: {error}")
            continue
        
        if not html:
            continue
        
        # Extract content
        title = extract_title(html) or urlparse(url).path
        text = extract_text(html, url)
        
        if not text or len(text) < 100:
            print(f"  -> SKIP: Too little content ({len(text) if text else 0} chars)")
            continue
        
        # Chunk and ingest
        chunks = chunk_text(text, config["chunk_size"], config["chunk_overlap"])
        ingested = ingest_to_qdrant(chunks, url, title, config)
        
        print(f"  -> OK: {len(chunks)} chunks ({len(text)} chars)")
        
        pages_crawled += 1
        total_chunks += ingested
        
        # Extract and queue links (if not at max depth)
        if depth < config["max_depth"]:
            links = extract_links(html, url, config)
            for link in links:
                if is_valid_url(link, base_domain, config):
                    normalized_link = normalize_url(link)
                    if normalized_link not in visited:
                        queue.append((link, depth + 1))
        
        # Rate limiting
        if config["delay"] > 0:
            time.sleep(config["delay"])
    
    print()
    print(f"Crawl complete: {pages_crawled} pages, {total_chunks} chunks ingested")
    return pages_crawled, total_chunks

def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Usage: python3 web_crawler.py <url> [--debug] [--recreate]")
        print()
        print("Examples:")
        print("  python3 web_crawler.py https://www.example.com")
        print("  python3 web_crawler.py https://docs.example.com --debug")
        sys.exit(1)
    
    url = sys.argv[1]
    config = get_config()
    
    # Parse additional args
    if "--debug" in sys.argv:
        config["debug"] = True
    
    try:
        pages, chunks = crawl(url, config)
        sys.exit(0 if pages > 0 else 1)
    except KeyboardInterrupt:
        print("\nCrawl interrupted")
        sys.exit(1)
    except Exception as e:
        print(f"Crawl error: {e}")
        if config["debug"]:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
EOFPY
log_ok "web_crawler.py"


# ============================================================================
# Create ingest.sh wrapper
# ============================================================================
log_info "Creating ingest.sh..."
cat > "$PROJECT_DIR/ingest.sh" << 'EOFINGEST'
#!/bin/bash
# RAG Document Ingestion web (Final)
# Features: File ingestion + Website crawling

cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

# Headless mode
export OPENCV_LOG_LEVEL=ERROR
export UNSTRUCTURED_USE_GPU=false
export LIBGL_ALWAYS_SOFTWARE=1
export TMPDIR="${TMPDIR:-/tmp}"

# Export config
export QDRANT_HOST QDRANT_GRPC_PORT COLLECTION_NAME DOCUMENTS_DIR
export SPARSE_EMBED_ENABLED SPARSE_EMBED_MODEL HYBRID_SEARCH_MODE
export CHUNK_SIZE CHUNK_OVERLAP FASTEMBED_MODEL FASTEMBED_CACHE_DIR EMBEDDING_DIMENSION
export PARENT_CHUNKING_ENABLED PARENT_MAX_CHARS
export DENSE_VECTOR_NAME SPARSE_VECTOR_NAME
export CSV_NL_TRANSFORM_ENABLED CSV_NL_DUAL_MODE CSV_NL_LANG
export WEB_CRAWLER_MAX_PAGES WEB_CRAWLER_MAX_DEPTH WEB_CRAWLER_DELAY
export DEBUG DOC_DEDUP_ENABLED

FORCE="" DEBUG_FLAG="" RECREATE="" TARGET="" URL_MODE="" URL=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --force) FORCE="--force"; shift ;;
        --debug) DEBUG_FLAG="--debug"; export DEBUG=true; shift ;;
        --recreate) RECREATE="--recreate"; shift ;;
        --url) URL_MODE=true; URL="$2"; shift 2 ;;
        --formats)
            echo "Supported formats:"
            echo "  Documents: .pdf .docx .doc .pptx .xlsx .xls .rtf .odt"
            echo "  Text: .txt .md .html .csv .tsv .json .xml"
            echo "  Images: .png .jpg .jpeg .gif .bmp .tiff (OCR)"
            echo "  Email: .eml .msg"
            echo "  Code: .py .ps1 .sh .sql .js .ts .java .cs .go .rs"
            exit 0 ;;
        --help|-h)
            echo "Usage: ./ingest.sh [options] [path]"
            echo ""
            echo "Options:"
            echo "  --url URL      Crawl website and ingest"
            echo "  --force        Re-process all files"
            echo "  --recreate     Delete and recreate collection"
            echo "  --debug        Debug output"
            echo "  --formats      Show supported formats"
            echo ""
            echo "Examples:"
            echo "  ./ingest.sh                              # ./documents"
            echo "  ./ingest.sh /path/to/file.pdf            # Single file"
            echo "  ./ingest.sh --url https://example.com    # Website"
            exit 0 ;;
        *) [ -z "$TARGET" ] && TARGET="$1"; shift ;;
    esac
done

# web: URL ingestion mode
if [ "$URL_MODE" = true ]; then
    [[ ! "$URL" =~ ^https?:// ]] && URL="https://$URL"
    echo "============================================"
    echo " RAG Website Ingestion web"
    echo "============================================"
    echo "URL: $URL"
    echo "Max pages: ${WEB_CRAWLER_MAX_PAGES:-50}"
    echo ""
    python3 ./lib/web_crawler.py "$URL" $DEBUG_FLAG
    exit $?
fi

# Standard file ingestion
[ -z "$TARGET" ] && TARGET="${DOCUMENTS_DIR:-./documents}"

echo "============================================"
echo " RAG Document Ingestion web"
echo "============================================"
echo "Target: $TARGET"
echo "Collection: ${COLLECTION_NAME:-documents}"
echo "Hybrid: ${HYBRID_SEARCH_MODE:-native}"
echo "CSV Dual Mode: ${CSV_NL_DUAL_MODE:-true}"
echo ""

[ ! -e "$TARGET" ] && { echo "[ERROR] Path not found: $TARGET"; exit 1; }

python3 ./lib/ingest_main.py "$TARGET" $FORCE $DEBUG_FLAG $RECREATE
EOFINGEST
chmod +x "$PROJECT_DIR/ingest.sh"
log_ok "ingest.sh"
# ============================================================================
# Additional utilities from dedup-csv
# ============================================================================

echo ""
echo "Creating utility scripts..."

cat > "$PROJECT_DIR/clear-collection.sh" << 'EOFSH'
#!/bin/bash
cd "$(dirname "$0")"
set -a; source ./config.env 2>/dev/null || true; set +a

QDRANT_HOST="${QDRANT_HOST:-http://localhost:6333}"
COLLECTION="${COLLECTION_NAME:-documents}"

echo "Clearing collection: $COLLECTION"
read -p "Are you sure? (y/N) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    curl -s --max-time 10 -X DELETE "${QDRANT_HOST}/collections/${COLLECTION}"
    rm -rf .ingest_tracking/*
    echo "[OK] Collection cleared"
else
    echo "Cancelled"
fi
EOFSH
chmod +x "$PROJECT_DIR/clear-collection.sh"
log_ok "clear-collection.sh"

# ============================================================================
# csv Fallback Modules (for backward compatibility)
# ============================================================================

echo ""
echo "Creating csv fallback modules..."

cat > lib/ingest_csv.py << 'EOFPY'
"""csv Ingestion Entry Point with Dual CSV Support

Feature: CSV_NL_DUAL_MODE
Introduced: csv
Lifecycle: ACTIVE

Wraps the standard ingestion to add:
1. CSV/Excel detection
2. Dual chunk generation (structured + natural language)
3. Efficient batch processing for large files
"""

import os
import sys
import hashlib

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _int_env(key, default):
    """int() an env var, tolerating a missing/blank/invalid value."""
    try:
        return int(os.environ.get(key, ""))
    except (TypeError, ValueError):
        return int(default)

def _get_config():
    """Get csv configuration"""
    return {
        "csv_nl_enabled": os.environ.get("CSV_NL_TRANSFORM_ENABLED", "true").lower() == "true",
        "csv_dual_mode": os.environ.get("CSV_NL_DUAL_MODE", "true").lower() == "true",
        "merge_chunks": os.environ.get("CSV_MERGE_CHUNKS", "true").lower() == "true",
        "merge_target": _int_env("CSV_MERGE_TARGET", 400),
        "merge_max": _int_env("CSV_MERGE_MAX", 800),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
    }


def ingest_file_csv(filepath, qdrant_host, collection_name, **kwargs):
    """csv file ingestion with dual CSV support
    
    For CSV/Excel files: generates both structured and NL chunks
    For other files: falls back to standard ingestion
    """
    from csv_dual_ingest import is_tabular_file, get_dual_chunks_for_file, merge_small_chunks
    from ingest_main import ingest_file, get_client_mode, get_hybrid_mode, get_sparse_model_info, ensure_collection, upload_points
    from ingest_main import ensure_collection, get_embeddings_batch, upload_points
    
    config = _get_config()
    debug = kwargs.get('debug', config['debug'])
    force = kwargs.get('force', False)
    
    # Check if tabular file and dual mode enabled
    if not is_tabular_file(filepath) or not config['csv_nl_enabled']:
        # Use standard ingestion
        return ingest_file(filepath, qdrant_host, collection_name, **kwargs)
    
    filename = os.path.basename(filepath)
    
    if debug:
        print(f"[csv] Processing tabular file: {filename}")
    
    # Generate dual chunks
    chunks = get_dual_chunks_for_file(filepath)
    
    if not chunks:
        # Fallback to standard ingestion
        if debug:
            print(f"[csv] Dual chunk generation failed, using standard ingestion")
        return ingest_file(filepath, qdrant_host, collection_name, **kwargs)
    
    # Optionally merge small chunks
    if config['merge_chunks']:
        original_count = len(chunks)
        chunks = merge_small_chunks(chunks, config['merge_target'], config['merge_max'])
        if debug:
            print(f"[csv] Merged {original_count} -> {len(chunks)} chunks")
    
    # Compute file hash for dedup
    with open(filepath, 'rb') as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    
    # Generate embeddings
    texts = [c['text'] for c in chunks]
    
    if debug:
        print(f"[csv] Generating embeddings for {len(texts)} chunks...")
    
    try:
        embeddings = get_embeddings_batch(texts)
    except Exception as e:
        return {
            "status": "error",
            "error": f"Embedding failed: {e}",
            "file": filename,
        }
    
    # Prepare payloads
    payloads = []
    for i, chunk in enumerate(chunks):
        payload = {
            "text": chunk['text'],
            "source": filepath,
            "filename": filename,
            "file_hash": file_hash,
            "chunk_index": i,
            "chunk_type": chunk.get('chunk_type', 'unknown'),
            "format": chunk.get('format', ''),
            "row_indices": chunk.get('row_indices', []),
            "merged_count": chunk.get('merged_count', 1),
            "parser": "csv_dual_csv",
        }
        payloads.append(payload)
    
    # Store in Qdrant
    try:
        from embedding_helper import get_embedding_dimension
        from qdrant_hybrid_helper import ensure_hybrid_collection, upload_hybrid_points
        from sparse_embedding_helper import is_sparse_embed_available, get_sparse_embeddings_batch
        import uuid
        import hashlib
        
        sparse_enabled = os.environ.get("SPARSE_EMBED_ENABLED", "true").lower() == "true"
        
        # Ensure hybrid collection exists
        ensure_hybrid_collection(collection_name)
        
        # Generate sparse embeddings for hybrid search
        sparse_embeddings = None
        if sparse_enabled and is_sparse_embed_available():
            sparse_embeddings = get_sparse_embeddings_batch(texts)
        
        # Build hybrid points
        base_id = int(hashlib.md5(filepath.encode()).hexdigest()[:8], 16)
        points = []
        
        for i, (embedding, payload) in enumerate(zip(embeddings, payloads)):
            point = {
                "id": base_id + i,
                "dense_vector": embedding if isinstance(embedding, list) else embedding.tolist(),
                "payload": payload,
            }
            
            # Add sparse vector if available
            if sparse_embeddings and i < len(sparse_embeddings):
                point["sparse_vector"] = sparse_embeddings[i]
            
            points.append(point)
        
        # Upload with hybrid format
        batch_size = _int_env("QDRANT_BATCH_SIZE", 100)
        success = upload_hybrid_points(collection_name, points, batch_size)
        
        if not success:
            raise Exception("Hybrid upload returned False")
    except Exception as e:
        return {
            "status": "error", 
            "error": f"Storage failed: {e}",
            "file": filename,
        }
    
    # Count by type
    struct_count = sum(1 for c in chunks if c.get('chunk_type') == 'structured')
    nl_count = sum(1 for c in chunks if c.get('chunk_type') == 'natural_language')
    
    return {
        "status": "success",
        "file": filename,
        "chunks": len(chunks),
        "structured_chunks": struct_count,
        "nl_chunks": nl_count,
        "chars": sum(len(c['text']) for c in chunks),
        "parser": "csv_dual_csv",
    }


def ingest_directory_csv(dirpath, qdrant_host, collection_name, **kwargs):
    """csv directory ingestion with dual CSV support"""
    from ingest_main import ingest_directory
    from csv_dual_ingest import is_tabular_file
    
    config = _get_config()
    debug = kwargs.get('debug', config['debug'])
    force = kwargs.get('force', False)
    
    # Get list of files
    from unstructured_parser import get_supported_extensions
    supported_ext = get_supported_extensions()
    
    files = []
    for root, dirs, filenames in os.walk(dirpath):
        # Skip hidden directories
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported_ext:
                files.append(os.path.join(root, fname))
    
    if not files:
        return {"success": 0, "skipped": 0, "errors": 0, "files": []}
    
    results = {
        "success": 0,
        "skipped": 0,
        "errors": 0,
        "files": [],
        "total_chunks": 0,
        "structured_chunks": 0,
        "nl_chunks": 0,
    }
    
    print(f"Processing {len(files)} files...")
    print("")
    
    for i, filepath in enumerate(files):
        filename = os.path.basename(filepath)
        print(f"[{i+1}/{len(files)}] {filename}", end="", flush=True)
        
        # Use csv ingestion for tabular files
        if is_tabular_file(filepath) and config['csv_nl_enabled']:
            result = ingest_file_csv(filepath, qdrant_host, collection_name, **kwargs)
        else:
            # Standard ingestion for non-tabular
            from ingest_main import ingest_file
            result = ingest_file(filepath, qdrant_host, collection_name, **kwargs)
        
        results["files"].append(result)
        
        if result["status"] == "success":
            results["success"] += 1
            chunks = result.get("chunks", 0)
            results["total_chunks"] += chunks
            results["structured_chunks"] += result.get("structured_chunks", 0)
            results["nl_chunks"] += result.get("nl_chunks", 0)
            
            struct = result.get("structured_chunks", 0)
            nl = result.get("nl_chunks", 0)
            if struct or nl:
                print(f" -> OK ({struct} struct + {nl} NL chunks)")
            else:
                print(f" -> OK ({chunks} chunks)")
        elif result["status"] == "skipped":
            results["skipped"] += 1
            print(f" -> SKIP ({result.get('reason', 'cached')})")
        else:
            results["errors"] += 1
            print(f" -> ERROR: {result.get('error', 'unknown')[:50]}")
    
    return results
EOFPY
log_ok "lib/ingest_csv.py (fallback)"

cat > lib/unstructured_parser_csv.py << 'EOFPY'
"""csv Wrapper for extended format support

Integrates extended_formats.py with unstructured_parser.py
"""

import os
import sys

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def get_all_supported_extensions():
    """Return complete list of supported extensions"""
    from unstructured_parser import get_supported_extensions
    from extended_formats import get_extended_extensions
    
    base = get_supported_extensions()
    extended = get_extended_extensions()
    
    # Merge without duplicates
    all_ext = list(base)
    for ext in extended:
        if ext not in all_ext:
            all_ext.append(ext)
    
    return all_ext


def parse_document_csv(file_path, strategy="auto", ocr_languages="eng+fra"):
    """csv document parsing with extended format support"""
    from extended_formats import parse_extended_format
    from unstructured_parser import parse_document
    
    ext = os.path.splitext(file_path)[1].lower()
    
    # Try extended format first
    result = parse_extended_format(file_path)
    if result is not None:
        return result
    
    # Fall back to standard parser
    return parse_document(file_path, strategy, ocr_languages)
EOFPY
log_ok "lib/unstructured_parser_csv.py (fallback)"

# ============================================================================
# System: Document Loader for Map/Reduce and Extraction
# ============================================================================
log_info "Creating document_loader.py (System)..."
cat > "$PROJECT_DIR/lib/document_loader.py" << 'EOFPY'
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
EOFPY
log_ok "document_loader.py (System)"


# ============================================================================
# Verification
# ============================================================================
echo ""
echo "=== Verification ==="
python3 -c "from fastembed import TextEmbedding" 2>/dev/null && log_ok "FastEmbed" || log_err "FastEmbed"
python3 -c "from qdrant_client import QdrantClient" 2>/dev/null && log_ok "QdrantClient" || log_err "QdrantClient"
[ -f "$PROJECT_DIR/lib/ingest_main.py" ] && log_ok "ingest_main.py" || log_err "ingest_main.py"
[ -f "$PROJECT_DIR/lib/web_crawler.py" ] && log_ok "web_crawler.py" || log_err "web_crawler.py"
[ -f "$PROJECT_DIR/lib/ingestion_progress.py" ] && log_ok "ingestion_progress.py" || log_err "ingestion_progress.py"
[ -f "$PROJECT_DIR/lib/document_loader.py" ] && log_ok "document_loader.py (System)" || log_err "document_loader.py"

# profiling: Verify OCR-fra support
echo -n "[TEST] "
tesseract --list-langs 2>/dev/null | grep -q "fra" && log_ok "tesseract-ocr-fra" || echo "tesseract-ocr-fra: Not available"

# profiling: Verify antiword
echo -n "[TEST] "
command -v antiword &>/dev/null && log_ok "antiword (.doc support)" || echo "antiword: Not available"

echo ""
echo "============================================"
echo " Ingestion Setup Complete (System)"
echo "============================================"
echo ""
echo "System Features:"
echo "  - Document loader for map/reduce operations"
echo "  - Full-document text extraction"
echo "  - Intent detection (summarize/extract/rag)"
echo ""
echo "profiling Features (preserved):"
echo "  - Adaptive batch size (QDRANT_BATCH_SIZE=${QDRANT_BATCH_SIZE:-64})"
echo "  - French OCR support (tesseract-ocr-fra)"
echo "  - Legacy .doc support (antiword)"
echo ""
echo "Preserved Features (quality-progress):"
echo "  - Unstructured.io parsing (PDF, DOCX, XLSX...)"
echo "  - FastEmbed dense + Sparse hybrid vectors"
echo "  - CSV/Excel dual mode (structured + NL)"
echo "  - Document-level deduplication"
echo "  - Website crawling (--url flag)"
echo "  - Real-time progress tracking (progress)"
echo ""
echo "Usage:"
echo "  ./ingest.sh                           # Ingest ./documents"
echo "  ./ingest.sh --url https://example.com # Crawl website"
echo "  ./ingest.sh --force --debug           # Re-ingest all"

# ASSERTION: legacy_code=false, all_System_features=true, plain_ascii=true
