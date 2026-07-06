
"""
ingestion/chunker.py
---------------------
Splits loaded document pages into ChunkRecord objects.

Why chunking is critical:
  Full documents are too large and noisy for retrieval.
  We need smaller, focused passages.

  Too small  → good precision, bad completeness (misses context)
  Too large  → bad precision (retrieves irrelevant content too)
  ~700-1000 chars is a common sweet spot.

The RecursiveCharacterTextSplitter tries to split on structural
boundaries first (headings → paragraphs → sentences → words),
which preserves meaning better than blind fixed-size slicing.
"""
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP
from models.schemas import ChunkRecord


def sha1_text(text: str) -> str:
    """
    Stable, deterministic hash for a chunk.

    Why hash-based IDs?
      - Same content always gets the same ID
      - Makes deduplication easy
      - Avoids random UUIDs that change on re-ingestion
    """
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


class Chunker:
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Try splitting on these boundaries in order (largest → smallest)
            # This preserves document structure as much as possible.
            separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

    def chunk_document(
        self,
        doc_id: str,
        source_name: str,
        pages: List[Dict[str, Any]],
    ) -> List[ChunkRecord]:
        """
        Convert a list of page dicts → list of ChunkRecord objects.

        Each ChunkRecord keeps the metadata of its parent page:
        page number, title, section — so we can cite sources precisely later.
        """
        chunks: List[ChunkRecord] = []

        for page_obj in pages:
            page    : Optional[int] = page_obj.get("page")
            title   : str           = page_obj.get("title", source_name)
            section : str           = page_obj.get("section", "")
            text    : str           = page_obj["text"]

            split_texts = self.splitter.split_text(text)

            # cursor tracks approximate position inside the page text
            # (not perfect, but good enough for citation snippets)
            cursor = 0
            for idx, chunk_text in enumerate(split_texts):
                start_char = text.find(chunk_text[:80], cursor)
                if start_char < 0:
                    start_char = cursor
                end_char = start_char + len(chunk_text)
                cursor = max(cursor, end_char - 50)

                chunk_id = f"{doc_id}:{page or 0}:{idx}:{sha1_text(chunk_text)[:10]}"

                chunks.append(ChunkRecord(
                    chunk_id    = chunk_id,
                    doc_id      = doc_id,
                    source_name = source_name,
                    text        = chunk_text,
                    title       = title,
                    section     = section,
                    page        = page,
                    start_char  = start_char,
                    end_char    = end_char,
                    metadata    = {
                        "source_name": source_name,
                        "title"      : title,
                        "section"    : section,
                        "page"       : page,
                        "doc_id"     : doc_id,
                    },
                ))

        return chunks