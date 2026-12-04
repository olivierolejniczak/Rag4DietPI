"""Query entry point - imports hybrid search before query_main

Feature: SPARSE_EMBED_ENABLED (hybrid)
Introduced: hybrid
Lifecycle: ACTIVE

Ensures hybrid_search module is loaded with proper sparse support.
"""
import os
import sys

# Add lib to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import modules in correct order
from hybrid_search import hybrid_search, get_hybrid_mode

# Now import and run query_main
from query_main import main

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("Usage: python query_entry.py 'your question'")
