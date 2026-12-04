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
