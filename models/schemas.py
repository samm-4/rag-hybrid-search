
"""
models/schemas.py
-----------------
Data classes and Pydantic models used across the entire pipeline.

Think of this as the "contract" between pipeline stages.
Every stage agrees on what a ChunkRecord looks like,
what an AskRequest looks like, etc.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Core data unit ────────────────────────────────────────────────────────────

@dataclass
class ChunkRecord:
    """
    One retrievable piece of text from a document.

    This is the atomic unit the entire RAG system works with.
    Instead of retrieving a full document (too noisy, too large),
    we retrieve precise chunks — smaller passages with source metadata.

    Fields:
        chunk_id    : unique ID for this chunk (deterministic hash-based)
        doc_id      : which document this came from
        source_name : original filename (e.g. "policy.pdf")
        text        : the actual passage text
        title       : document title (or filename stem)
        section     : section heading if detectable
        page        : page number (PDFs only)
        start_char  : approximate position in source text
        end_char    : approximate end position
        metadata    : flexible dict for any extra info
    """
    chunk_id    : str
    doc_id      : str
    source_name : str
    text        : str
    title       : str
    section     : str
    page        : Optional[int]
    start_char  : int
    end_char    : int
    metadata    : Dict[str, Any] = field(default_factory=dict)


# ── API request/response models ───────────────────────────────────────────────

class AskRequest(BaseModel):
    """
    What the user sends to /ask.

    question    : the actual user query
    top_k       : how many chunks reach the LLM (less = faster, more focused)
    candidate_k : how many candidates enter reranking (wider net before filtering)
    filters     : optional metadata filters e.g. {"source_name": "policy.pdf"}
    include_debug: if True, response includes internal retrieval traces
    """
    question     : str            = Field(..., min_length=3)
    top_k        : int            = Field(6,   ge=1, le=20)
    candidate_k  : int            = Field(20,  ge=5, le=100)
    filters      : Optional[Dict[str, Any]] = None
    include_debug: bool           = False


class Citation(BaseModel):
    """
    A reference to the chunk that supported the answer.
    Gives traceability — you can see exactly which file/page/section was used.
    """
    chunk_id    : str
    source_name : str
    title       : str
    section     : str
    page        : Optional[int]
    snippet     : str   # first 280 chars of the chunk text


class AskResponse(BaseModel):
    """
    What /ask returns.
    answer    : LLM-generated answer grounded in retrieved chunks
    citations : list of supporting chunk references
    debug     : optional internal retrieval traces (for learning/debugging)
    """
    answer    : str
    citations : List[Citation]
    debug     : Optional[Dict[str, Any]] = None