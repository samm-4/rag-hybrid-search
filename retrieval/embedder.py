
"""
retrieval/embedder.py
----------------------
Dense (semantic) retrieval using sentence-transformer embeddings + Qdrant.
"""
import uuid
from typing import Any, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

from config import (
    COLLECTION_NAME, DEFAULT_VECTOR_K,
    EMBED_MODEL, QDRANT_PATH,
)
from models.schemas import ChunkRecord


def chunk_id_to_uuid(chunk_id: str) -> str:
    """
    Convert our custom chunk_id string into a valid UUID for Qdrant.
    uuid5 is deterministic — same chunk_id always gives same UUID.
    So re-ingesting the same file won't create duplicates.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class DenseRetriever:
    def __init__(self):
        print("Loading embedding model...")
        self.embedder   = SentenceTransformer(EMBED_MODEL)
        self.vector_dim = self.embedder.get_sentence_embedding_dimension()
        self.qdrant     = QdrantClient(path=QDRANT_PATH)
        self._ensure_collection()
        print(f"Qdrant ready. Collection: {COLLECTION_NAME}")

    def _ensure_collection(self):
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if COLLECTION_NAME in existing:
            return
        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=qmodels.VectorParams(
                size=self.vector_dim,
                distance=qmodels.Distance.COSINE,
            ),
        )

    def index_chunks(self, chunks: List[ChunkRecord]) -> None:
        if not chunks:
            return

        texts      = [c.text for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        points = []
        for chunk, vector in zip(chunks, embeddings):
            points.append(qmodels.PointStruct(
                id      = chunk_id_to_uuid(chunk.chunk_id),  # valid UUID for Qdrant
                vector  = vector.tolist(),
                payload = {
                    "chunk_id"   : chunk.chunk_id,   # original ID kept in payload
                    "doc_id"     : chunk.doc_id,
                    "source_name": chunk.source_name,
                    "title"      : chunk.title,
                    "section"    : chunk.section,
                    "page"       : chunk.page,
                    "text"       : chunk.text,
                    "start_char" : chunk.start_char,
                    "end_char"   : chunk.end_char,
                },
            ))

        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(
        self,
        query  : str,
        top_k  : int = DEFAULT_VECTOR_K,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, float]]:
        query_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

        result = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=top_k,
            query_filter=self._build_filter(filters),
            with_payload=True,
        )

        # Return original chunk_id from payload (not the internal Qdrant UUID)
        return [(hit.payload["chunk_id"], float(hit.score)) for hit in result.points]

    def _build_filter(self, filters: Optional[Dict[str, Any]]) -> Optional[qmodels.Filter]:
        if not filters:
            return None
        conditions = []
        for key, value in filters.items():
            if isinstance(value, list):
                conditions.append(qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=value)))
            else:
                conditions.append(qmodels.FieldCondition(key=key, match=qmodels.MatchValue(value=value)))
        return qmodels.Filter(must=conditions)