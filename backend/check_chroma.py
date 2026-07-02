"""
check_chroma.py
---------------
Run this FIRST to diagnose your ChromaDB setup before starting the server.

Usage:
    python check_chroma.py

It will tell you exactly what collections exist and what path to use.
"""

import sys
import os
from pathlib import Path

# ── Try to find chroma_db ─────────────────────────────────────
SEARCH_PATHS = [
    "./chroma_db",
    "../chroma_db",
    "D:/LexVerify_backend/embeddings/chroma_db",
    "D:/LexVerify_backend/backend/chroma_db",
]

# Also check env
env_path = os.getenv("CHROMA_DB_PATH", "")
if env_path:
    SEARCH_PATHS.insert(0, env_path)

print("=" * 55)
print("  flowZint — ChromaDB Diagnostic")
print("=" * 55)

found_path = None
for p in SEARCH_PATHS:
    resolved = Path(p).resolve()
    exists   = resolved.exists()
    print(f"  {'✅' if exists else '❌'} {resolved}")
    if exists and found_path is None:
        found_path = str(resolved)

if not found_path:
    print("\n  ❌ chroma_db folder not found in any expected location.")
    print("  Make sure you copied the chroma_db folder from Google Drive.")
    print("  Then set CHROMA_DB_PATH in your .env file to its full path.")
    sys.exit(1)

print(f"\n  Using: {found_path}")

# ── List collections ──────────────────────────────────────────
try:
    import chromadb
    client = chromadb.PersistentClient(path=found_path)
    collections = client.list_collections()

    print(f"\n  Collections found: {len(collections)}")
    for col in collections:
        print(f"    • {col.name}  ({col.count()} docs)")

    names = [c.name for c in collections]

    if "india_constitution" not in names:
        print("\n  ⚠️  'india_constitution' collection missing.")
        print("  This means either:")
        print("  1. The ingestion notebook didn't finish for the constitution")
        print("  2. You copied the wrong chroma_db folder")
        print("  3. The collection was saved under a different name")

    if "sc_judgments" not in names:
        print("\n  ⚠️  'sc_judgments' collection missing.")

    if "india_constitution" in names and "sc_judgments" in names:
        print("\n  ✅ Both collections present. Set this in your .env:")
        print(f"  CHROMA_DB_PATH={found_path}")

except Exception as e:
    print(f"\n  ❌ ChromaDB error: {e}")
    print("  Try: pip install chromadb")