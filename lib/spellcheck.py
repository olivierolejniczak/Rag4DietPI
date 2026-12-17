"""Spellcheck module using pyspellchecker with whitelist support

Feature: SPELLCHECK_ENABLED
Introduced: dedup, Updated: cache
Lifecycle: ACTIVE

cache CHANGE: Added whitelist support for company/product names.
web CHANGE: Uses pyspellchecker instead of autocorrect.
pyspellchecker has BUNDLED dictionaries - no network download needed.

Config:
  SPELLCHECK_ENABLED=true|false
  SPELLCHECK_LANG=fr|en|auto (auto tries both)
  SPELLCHECK_WHITELIST_FILE=./cache/spellcheck_whitelist.txt
"""

import os
import sys
import re

_spellers = {}  # Cache spellers by language
_init_failed = set()  # Track failed inits
_whitelist = None  # Cache whitelist (lowercase set)
_whitelist_loaded = False

# Default whitelist - common IT terms that spellcheckers mangle
DEFAULT_WHITELIST = {
    # Common IT products/services
    'ninjarmm', 'datto', 'connectwise', 'autotask', 'kaseya',
    'pulseway', 'atera', 'syncro', 'acronis', 'veeam',
    'fortinet', 'sophos', 'crowdstrike', 'sentinelone',
    'zscaler', 'okta', 'jamf', 'intune', 'autopilot',
    'cloudshield', 'acme',  # User companies
    # Cloud providers
    'aws', 'azure', 'gcp', 'oci', 'digitalocean', 'vultr', 'linode', 'ovh', 'scaleway',
    # Software
    'kubernetes', 'kubectl', 'terraform', 'ansible', 'grafana',
    'prometheus', 'elasticsearch', 'kibana', 'logstash', 'splunk',
    'qdrant', 'ollama', 'langchain', 'llama', 'mistral', 'qwen',
    'searxng', 'nginx', 'haproxy', 'traefik', 'caddy',
    # Microsoft
    'onedrive', 'sharepoint', 'powerbi', 'powershell', 'powerapps',
    'entra', 'copilot', 'onenote', 'yammer', 'planner',
    # Protocols/tech terms
    'oauth', 'saml', 'ldap', 'kerberos', 'ntlm', 'smtp', 'imap',
    'grpc', 'graphql', 'websocket', 'webhook', 'oauth2',
    # File formats
    'json', 'yaml', 'toml', 'ndjson', 'parquet', 'avro',
    # French IT terms
    'infogérance', 'hébergement', 'dépannage', 'infra',
}

def _get_config():
    """Get spellcheck configuration"""
    return {
        "enabled": os.environ.get("SPELLCHECK_ENABLED", "true").lower() == "true",
        "lang": os.environ.get("SPELLCHECK_LANG", "auto"),
        "debug": os.environ.get("DEBUG", "").lower() == "true",
        "whitelist_file": os.environ.get("SPELLCHECK_WHITELIST_FILE", "./cache/spellcheck_whitelist.txt"),
    }

def load_whitelist(force_reload=False):
    """Load whitelist from file and defaults
    
    Returns:
        set: Lowercase whitelist terms
    """
    global _whitelist, _whitelist_loaded
    
    if _whitelist_loaded and not force_reload:
        return _whitelist
    
    config = _get_config()
    _whitelist = set(DEFAULT_WHITELIST)  # Start with defaults
    
    whitelist_file = config["whitelist_file"]
    
    if os.path.exists(whitelist_file):
        try:
            with open(whitelist_file, 'r', encoding='utf-8') as f:
                for line in f:
                    term = line.strip().lower()
                    if term and not term.startswith('#'):
                        _whitelist.add(term)
            if config["debug"]:
                print(f"[cache] Loaded {len(_whitelist)} whitelist terms", file=sys.stderr)
        except Exception as e:
            if config["debug"]:
                print(f"[cache] Whitelist load error: {e}", file=sys.stderr)
    
    _whitelist_loaded = True
    return _whitelist

def add_to_whitelist(term):
    """Add a term to the whitelist file
    
    Args:
        term: Term to add (case-insensitive)
    
    Returns:
        bool: True if added, False if already exists
    """
    config = _get_config()
    whitelist = load_whitelist()
    term_lower = term.strip().lower()
    
    if term_lower in whitelist:
        return False
    
    whitelist_file = config["whitelist_file"]
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(whitelist_file), exist_ok=True)
    
    try:
        with open(whitelist_file, 'a', encoding='utf-8') as f:
            f.write(f"{term_lower}\n")
        _whitelist.add(term_lower)
        return True
    except Exception as e:
        if config["debug"]:
            print(f"[cache] Whitelist write error: {e}", file=sys.stderr)
        return False

def is_whitelisted(word):
    """Check if word is in whitelist
    
    Args:
        word: Word to check
    
    Returns:
        bool: True if whitelisted
    """
    whitelist = load_whitelist()
    return word.lower() in whitelist

def is_spellcheck_available():
    """Check if pyspellchecker is importable"""
    try:
        from spellchecker import SpellChecker
        return True
    except ImportError:
        return False

def get_speller(lang):
    """Get or create SpellChecker instance for language
    
    Args:
        lang: Language code (fr or en)
    
    Returns:
        SpellChecker instance or None if unavailable
    """
    global _spellers, _init_failed
    
    if lang in _init_failed:
        return None
    
    if lang in _spellers:
        return _spellers[lang]
    
    if not is_spellcheck_available():
        return None
    
    config = _get_config()
    
    try:
        from spellchecker import SpellChecker
        speller = SpellChecker(language=lang)
        _spellers[lang] = speller
        return speller
    except Exception as e:
        _init_failed.add(lang)
        if config["debug"]:
            print(f"[cache] Spellcheck [{lang}] unavailable: {type(e).__name__}", file=sys.stderr)
        return None

def detect_language(text):
    """Simple language detection based on common words"""
    text_lower = text.lower()
    
    fr_words = ['le', 'la', 'les', 'de', 'du', 'des', 'un', 'une', 'et', 'ou', 
                'pour', 'dans', 'avec', 'sur', 'que', 'qui', 'est', 'sont',
                'contrat', 'document', 'fichier', 'comment', 'pourquoi']
    
    en_words = ['the', 'a', 'an', 'of', 'and', 'or', 'for', 'in', 'with', 'on',
                'that', 'which', 'is', 'are', 'how', 'what', 'why', 'when']
    
    fr_count = sum(1 for w in fr_words if re.search(rf'\b{w}\b', text_lower))
    en_count = sum(1 for w in en_words if re.search(rf'\b{w}\b', text_lower))
    
    return 'fr' if fr_count >= en_count else 'en'

def correct_word(word, speller, protect_proper_noun=False):
    """Correct a single word"""
    if not word or len(word) < 3:
        return word
    
    # Skip whitelisted terms (cache)
    if is_whitelisted(word):
        return word
    
    # Skip if word looks like technical term
    if any(c.isupper() for c in word[1:]):  # camelCase
        return word
    if '_' in word or '-' in word:
        return word
    
    # Skip words with digits
    if any(c.isdigit() for c in word):
        return word
    
    # Do not rewrite a capitalized word in the middle of a sentence:
    # it is usually a proper noun (e.g. "Caen" would become "Cane").
    if protect_proper_noun and word[0].isupper():
        return word
    
    try:
        correction = speller.correction(word.lower())
        if correction and correction != word.lower():
            # Preserve original case
            if word[0].isupper():
                return correction.capitalize()
            return correction
    except Exception:
        pass
    
    return word

def correct_text(text, lang=None):
    """Apply spell correction to text
    
    Args:
        text: Input text
        lang: Language code (fr, en) or None for auto-detect
    
    Returns:
        str: Corrected text
    """
    config = _get_config()
    
    if not config["enabled"]:
        return text
    
    if lang is None:
        cfg_lang = config["lang"]
        if cfg_lang == "auto":
            lang = detect_language(text)
        else:
            lang = cfg_lang
    
    speller = get_speller(lang)
    if speller is None:
        return text
    
    # Split into words and correct
    words = re.findall(r'\b\w+\b|\W+', text)
    corrected = []
    sentence_start = True
    
    for word in words:
        if re.match(r'^\w+$', word):
            corrected.append(correct_word(word, speller, protect_proper_noun=not sentence_start))
            sentence_start = False
        else:
            corrected.append(word)
            if re.search(r'[.!?]\s*$', word) or '\n' in word:
                sentence_start = True
    
    return ''.join(corrected)

def correct_query(query):
    """Apply spell correction to a query
    
    Main entry point for query preprocessing.
    """
    if not query or not query.strip():
        return query
    
    return correct_text(query)

def extract_terms_from_collection():
    """Extract unique terms from Qdrant collection for whitelist suggestions
    
    Returns:
        set: Unique capitalized terms that might be company/product names
    """
    config = _get_config()
    terms = set()
    
    try:
        from qdrant_client import QdrantClient
        from collection_utils import list_ingest_collections
        
        qdrant_host = os.environ.get("QDRANT_HOST", "http://localhost:6333")
        base_collection = os.environ.get("COLLECTION_NAME", "documents")
        
        client = QdrantClient(url=qdrant_host)
        collections = list_ingest_collections(client, base_collection)
        
        # Scroll through every per-folder collection (or the base collection)
        for collection in collections:
            offset = None
            while True:
                results = client.scroll(
                    collection_name=collection,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )
                points, offset = results
                
                if not points:
                    break
                
                for point in points:
                    payload = point.payload or {}
                    # Extract from source filename (fall back to stored filepath)
                    source = payload.get("source", "") or payload.get("filepath", "")
                    if source:
                        # Get filename without extension
                        basename = os.path.splitext(os.path.basename(source))[0]
                        # Split by common separators
                        parts = re.split(r'[-_\s]+', basename)
                        for part in parts:
                            # Keep capitalized words or acronyms
                            if part and (part[0].isupper() or part.isupper()):
                                terms.add(part.lower())
                    
                    # Extract capitalized words from text
                    text = payload.get("text", "")
                    for word in re.findall(r'\b[A-Z][a-zA-Z]{2,}\b', text):
                        terms.add(word.lower())
                
                if offset is None:
                    break
        
        if config["debug"]:
            print(f"[cache] Extracted {len(terms)} potential terms from {len(collections)} collection(s)", file=sys.stderr)
        
    except Exception as e:
        if config["debug"]:
            print(f"[cache] Term extraction error: {e}", file=sys.stderr)
    
    return terms

def populate_whitelist_from_collection():
    """Auto-populate whitelist from indexed documents
    
    Returns:
        int: Number of new terms added
    """
    terms = extract_terms_from_collection()
    added = 0
    
    for term in terms:
        if add_to_whitelist(term):
            added += 1
    
    return added

# Backward compatibility
def correct_french(text):
    return correct_text(text, lang='fr')

def correct_english(text):
    return correct_text(text, lang='en')
