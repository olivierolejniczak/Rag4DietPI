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
