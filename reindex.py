import json
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.core.embeddings import embed_text
from app.config import INDEX_FILE

def reindex():
    if not INDEX_FILE.exists():
        print("No index file found.")
        return

    with open(INDEX_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Re-indexing {len(data.get('chunks', []))} chunks...")

    for chunk in data.get("chunks", []):
        content = chunk.get("content", "")
        # Re-compute embedding using the new logic
        new_vec = embed_text(content)
        chunk["embedding"] = new_vec

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("Re-indexing complete!")

if __name__ == "__main__":
    reindex()
