from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

UPLOAD_DIR = BASE_DIR / "data" / "uploads"
TEXT_DIR = BASE_DIR / "data" / "processed_text"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"
STORAGE_DIR = BASE_DIR / "data" / "storage"   # per-document FAISS indexes (Item 5)

for d in (UPLOAD_DIR, TEXT_DIR, VECTOR_STORE_DIR, STORAGE_DIR):
    d.mkdir(parents=True, exist_ok=True)

INDEX_FILE = VECTOR_STORE_DIR / "index.json"

CHUNK_SIZE = 200          # words per context chunk (~1000 chars)
CHUNK_OVERLAP = 30        # word overlap between chunks
EMBEDDING_DIM = 512       # CLIP output dimension
TOP_K = 5                 # chunks retrieved per query
ANSWER_SENTENCES = 5      # max sentences pulled into the final extractive answer
MAX_HISTORY_TURNS = 5     # rolling chat turns included in Gemini prompt (Item 7)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024   # 50 MB file size limit (Item 9)