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
