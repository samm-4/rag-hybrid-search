
"""
config.py
---------
All tunable settings live here.
Changing behavior? Change it here — not scattered across 10 files.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads your .env file automatically

# ── LLM ──────────────────────────────────────────────────────────────────────
GROQ_API_KEY    = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.1-8b-instant"   # free, fast, good enough for RAG

# ── Embedding model (runs locally, no API needed) ────────────────────────────
EMBED_MODEL     = "sentence-transformers/all-MiniLM-L6-v2"

# ── Reranker model (also local) ───────────────────────────────────────────────
RERANK_MODEL    = "cross-encoder/ms-marco-MiniLM-L6-v2"

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE      = 900   # max characters per chunk
CHUNK_OVERLAP   = 180   # overlap between consecutive chunks
                        # overlap prevents losing info at chunk boundaries

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K       = 6    # final chunks passed into the LLM prompt
DEFAULT_CANDIDATE_K = 20   # candidates kept after dense+lexical, before rerank
DEFAULT_VECTOR_K    = 20   # how many hits to pull from Qdrant
DEFAULT_BM25_K      = 20   # how many hits to pull from BM25
MAX_CONTEXT_CHUNKS  = 8    # hard cap — prevents token overflow in LLM

# ── Qdrant ────────────────────────────────────────────────────────────────────
COLLECTION_NAME = "rag_chunks"
CONFIG_DIR      = os.path.dirname(os.path.abspath(__file__))
QDRANT_PATH     = os.path.join(CONFIG_DIR, "qdrant_local_db")   # local file-based storage (no server needed)