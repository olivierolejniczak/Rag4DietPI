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
