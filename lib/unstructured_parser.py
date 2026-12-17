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
