
"""
main.py
--------
FastAPI app + RAGEngine.

RAGEngine is the conductor — it owns instances of all pipeline components
and wires them together in the right order.

Pipeline flow:
  INGEST:  load file → chunk → embed (Qdrant) + BM25 index
  QUERY:   dense search → BM25 search → RRF fusion → CrossEncoder rerank
            → assemble prompt → Groq LLM → return answer + citations
"""
import hashlib
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from config import DEFAULT_CANDIDATE_K, DEFAULT_TOP_K, MAX_CONTEXT_CHUNKS
from generation.generator import Generator
from ingestion.chunker import Chunker
from ingestion.loader import DocumentLoader
from models.schemas import AskRequest, AskResponse, ChunkRecord
from retrieval.embedder import DenseRetriever
from retrieval.fusion import Reranker, rrf_fuse
from retrieval.lexical import LexicalRetriever


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    Owns and coordinates all pipeline components.

    Why one engine class?
      FastAPI needs a single shared state across requests.
      All components (embedder, BM25, reranker, generator) are expensive to
      initialize — we do it once at startup, not per-request.
    """

    def __init__(self):
        print("\n=== Initializing RAG Engine ===")
        self.dense    = DenseRetriever()
        self.lexical  = LexicalRetriever()
        self.reranker = Reranker()
        self.generator= Generator()
        self.chunker  = Chunker()
        print("=== RAG Engine ready ===\n")

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest_paths(self, paths: Sequence[Path]) -> Dict[str, Any]:
        """
        Full ingestion flow for a list of file paths.
        Returns a summary dict.
        """
        all_chunks : List[ChunkRecord] = []
        ingested_docs = []

        for path in paths:
            pages  = DocumentLoader.load_file(path)
            doc_id = "doc_" + hashlib.sha1(
                (str(path.resolve()) + str(path.stat().st_mtime)).encode()
            ).hexdigest()[:16]

            chunks = self.chunker.chunk_document(
                doc_id=doc_id,
                source_name=path.name,
                pages=pages,
            )
            all_chunks.extend(chunks)
            ingested_docs.append({
                "doc_id"            : doc_id,
                "source_name"       : path.name,
                "pages_or_sections" : len(pages),
                "chunks"            : len(chunks),
            })

        if not all_chunks:
            return {"ingested_docs": ingested_docs, "total_chunks": 0}

        # Index into both retrieval systems
        print(f"Indexing {len(all_chunks)} chunks...")
        self.dense.index_chunks(all_chunks)       # → Qdrant (vector store)
        self.lexical.add_chunks(all_chunks)       # → BM25 (in-memory)
        print("Indexing complete.")

        return {
            "ingested_docs" : ingested_docs,
            "total_chunks"  : len(all_chunks),
        }

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query      : str,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        filters    : Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run hybrid retrieval:
          1. Dense search (semantic)
          2. BM25 search (keyword)
          3. RRF fusion
          4. CrossEncoder rerank
        """
        # Step 1 + 2: run both retrievers
        dense_results   = self.dense.search(query,   top_k=candidate_k, filters=filters)
        lexical_results = self.lexical.search(query, top_k=candidate_k, filters=filters)

        # Step 3: fuse rankings with RRF
        dense_ids   = [cid for cid, _ in dense_results]
        lexical_ids = [cid for cid, _ in lexical_results]
        fused       = rrf_fuse([dense_ids, lexical_ids])

        # Step 4: rerank top fused candidates with CrossEncoder
        fused_ids   = [cid for cid, _ in fused[:candidate_k]]
        chunk_store = self.lexical.chunk_store  # single source of truth for chunk text
        reranked    = self.reranker.rerank(query, fused_ids, chunk_store)

        return {
            "dense"   : dense_results,
            "lexical" : lexical_results,
            "fused"   : fused,
            "reranked": reranked,
        }

    # ── Answer ────────────────────────────────────────────────────────────────

    def answer(
        self,
        question     : str,
        top_k        : int = DEFAULT_TOP_K,
        candidate_k  : int = DEFAULT_CANDIDATE_K,
        filters      : Optional[Dict[str, Any]] = None,
        include_debug: bool = False,
    ) -> AskResponse:
        if self.lexical.total_chunks == 0:
            raise ValueError("No documents indexed yet. Call /ingest first.")

        retrieval   = self.retrieve(question, candidate_k=candidate_k, filters=filters)
        final_ids   = [cid for cid, _ in retrieval["reranked"][:min(top_k, MAX_CONTEXT_CHUNKS)]]
        chunks      = [self.lexical.chunk_store[cid] for cid in final_ids if cid in self.lexical.chunk_store]

        debug_info = None
        if include_debug:
            debug_info = {
                "dense_top10"   : retrieval["dense"][:10],
                "lexical_top10" : retrieval["lexical"][:10],
                "fused_top10"   : retrieval["fused"][:10],
                "reranked_top10": retrieval["reranked"][:10],
                "selected_ids"  : final_ids,
            }

        return self.generator.generate(
            question     = question,
            chunks       = chunks,
            debug_info   = debug_info,
            include_debug= include_debug,
        )


# ── FastAPI app ───────────────────────────────────────────────────────────────

app    = FastAPI(title="Production RAG Pipeline")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()


@app.get("/health")
def health():
    """Quick check — is the service alive and how many chunks are indexed?"""
    return {
        "status"        : "ok",
        "indexed_chunks": engine.lexical.total_chunks,
    }


@app.get("/api/documents")
def get_documents():
    """
    Get the list of unique document source names currently indexed.
    """
    try:
        sources = set()
        for chunk in engine.lexical.chunk_store.values():
            if hasattr(chunk, "source_name") and chunk.source_name:
                sources.add(chunk.source_name)
            elif isinstance(chunk, dict) and chunk.get("source_name"):
                sources.add(chunk["source_name"])
        return {"documents": sorted(list(sources))}
    except Exception as e:
        raise HTTPException(500, f"Error listing documents: {e}")


@app.post("/api/scan-docs")
def scan_local_docs():
    """
    Scan the backend/docs/ folder for documents and ingest them.
    This allows users to drop PDFs directly into the folder via file explorer/VS Code.
    """
    try:
        docs_dir = Path(__file__).parent / "docs"
        if not docs_dir.exists():
            docs_dir.mkdir(parents=True, exist_ok=True)
            
        allowed = {".pdf", ".txt", ".md", ".rst"}
        paths = [p for p in docs_dir.iterdir() if p.suffix.lower() in allowed]
        
        if not paths:
            return {"message": "No files found in backend/docs/.", "ingested_docs": [], "total_chunks": 0}
            
        result = engine.ingest_paths(paths)
        return result
    except Exception as e:
        raise HTTPException(500, f"Error scanning local docs: {e}")


@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    """
    Upload files to index them into the knowledge base.
    Supports: .pdf, .txt, .md, .rst
    """
    if not files:
        raise HTTPException(400, "No files provided.")

    allowed = {".pdf", ".txt", ".md", ".rst"}
    with tempfile.TemporaryDirectory() as tmpdir:
        paths: List[Path] = []
        for f in files:
            suffix = Path(f.filename).suffix.lower()
            if suffix not in allowed:
                raise HTTPException(400, f"Unsupported file type: {f.filename}")
            dest = Path(tmpdir) / f.filename
            dest.write_bytes(await f.read())
            paths.append(dest)

        result = engine.ingest_paths(paths)

    return result


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    Ask a question against the indexed knowledge base.
    Returns a grounded answer with citations.
    """
    try:
        return engine.answer(
            question     = req.question,
            top_k        = req.top_k,
            candidate_k  = req.candidate_k,
            filters      = req.filters,
            include_debug= req.include_debug,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"RAG error: {e}")