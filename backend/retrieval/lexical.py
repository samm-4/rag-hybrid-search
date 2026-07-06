
"""
retrieval/lexical.py
---------------------
Keyword-based retrieval using BM25.

Why BM25 alongside dense search?
  Dense search is great for meaning/semantics.
  But it often *misses* exact terms like:
    - error codes   (e.g. "ERR_CONNECTION_REFUSED")
    - identifiers   (e.g. "employee_id", "policy_2023_v4")
    - section refs  (e.g. "Section 4.2")
    - proper nouns  (e.g. "John Smith", "Hyderabad")

  BM25 (Best Match 25) is the classic algorithm behind search engines.
  It scores documents based on term frequency and document length.
  It's fast, explainable, and excellent for exact matches.

We keep this in-memory. In large systems, you'd use Elasticsearch/OpenSearch.
"""
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from config import DEFAULT_BM25_K
from models.schemas import ChunkRecord


def simple_tokenize(text: str) -> List[str]:
    """
    Lightweight regex tokenizer for BM25.

    We intentionally keep:
      - alphanumeric tokens
      - underscores, dashes, dots
    This handles identifiers like "policy_2023", "v4.2", "user-agent" correctly.

    We lowercase everything so "Policy" and "policy" match.
    """
    return re.findall(r"[A-Za-z0-9_\-\.]+", text.lower())


class LexicalRetriever:
    def __init__(self, persist_path: Optional[str] = None):
        if persist_path is None:
            import os
            # Get the backend directory (parent of retrieval/)
            backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.persist_path = os.path.join(backend_dir, "bm25_store.pkl")
        else:
            self.persist_path = persist_path
        self.chunk_store  : Dict[str, ChunkRecord] = {}
        self.corpus_ids   : List[str]              = []
        self.corpus_tokens: List[List[str]]        = []
        self.bm25                                  = None  # built after first ingest
        self.load_from_disk()

    def load_from_disk(self) -> None:
        """Load chunk store from disk if it exists and rebuild the BM25 index."""
        path = Path(self.persist_path)
        if path.exists():
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                    self.chunk_store = data.get("chunk_store", {})
                self._rebuild_index()
                print(f"Loaded {len(self.chunk_store)} chunks from BM25 disk cache.")
            except Exception as e:
                print(f"Failed to load BM25 disk cache: {e}")

    def save_to_disk(self) -> None:
        """Save chunk store to disk for persistence across restarts."""
        try:
            with open(self.persist_path, "wb") as f:
                pickle.dump({"chunk_store": self.chunk_store}, f)
            print("BM25 cache saved to disk.")
        except Exception as e:
            print(f"Failed to save BM25 cache: {e}")

    def add_chunks(self, chunks: List[ChunkRecord]) -> None:
        """
        Add new chunks to the in-memory store and rebuild BM25 index.

        Why rebuild on every add?
          BM25 needs the full corpus statistics (IDF scores) to rank properly.
          Partial updates aren't supported cleanly, so we rebuild.
          For large corpora you'd want an incremental approach, but this is fine
          for learning and moderate-scale use.
        """
        for chunk in chunks:
            self.chunk_store[chunk.chunk_id] = chunk
        self._rebuild_index()
        self.save_to_disk()

    def _rebuild_index(self) -> None:
        self.corpus_ids    = list(self.chunk_store.keys())
        self.corpus_tokens = [
            simple_tokenize(self.chunk_store[cid].text)
            for cid in self.corpus_ids
        ]
        if not self.corpus_tokens:
            self.bm25 = None
            return
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(
        self,
        query  : str,
        top_k  : int = DEFAULT_BM25_K,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Score all chunks against the query using BM25.
        Returns top_k as (chunk_id, score) list.
        """
        if not self.corpus_ids or self.bm25 is None:
            return []

        # Determine allowed chunk IDs if filters are specified
        allowed: Optional[Set[str]] = None
        if filters:
            allowed = {
                cid for cid, chunk in self.chunk_store.items()
                if self._matches_filters(chunk, filters)
            }
            if not allowed:
                return []

        query_tokens = simple_tokenize(query)
        raw_scores   = self.bm25.get_scores(query_tokens)

        scored = []
        for idx, score in enumerate(raw_scores):
            cid = self.corpus_ids[idx]
            if allowed is not None and cid not in allowed:
                continue
            scored.append((cid, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _matches_filters(self, chunk: ChunkRecord, filters: Dict[str, Any]) -> bool:
        """Manual filter check for BM25 (since it's not a DB that supports filters)."""
        payload = {
            "chunk_id"   : chunk.chunk_id,
            "doc_id"     : chunk.doc_id,
            "source_name": chunk.source_name,
            "title"      : chunk.title,
            "section"    : chunk.section,
            "page"       : chunk.page,
        }
        for key, value in filters.items():
            actual = payload.get(key)
            if isinstance(value, list):
                if actual not in value:
                    return False
            else:
                if actual != value:
                    return False
        return True

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        return self.chunk_store.get(chunk_id)

    @property
    def total_chunks(self) -> int:
        return len(self.chunk_store)