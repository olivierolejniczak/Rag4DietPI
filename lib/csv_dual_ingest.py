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
