
"""
retrieval/fusion.py
--------------------
Two things happen here:

1. RRF Fusion  —  combine dense + lexical rankings into one ranking
2. Reranking   —  score top candidates more precisely with a CrossEncoder

──────────────────────────────────────────────────────────────────────────────
WHY RRF (Reciprocal Rank Fusion)?

  Dense search returns scores like: 0.87, 0.83, 0.71 ...
  BM25 returns scores like       : 14.2, 8.9, 3.1 ...

  These are completely different scales. You cannot simply average them.

  RRF sidesteps this by ignoring raw scores and using RANK POSITIONS instead.
  Formula: score(doc) += 1 / (k + rank)
  where k=60 is a smoothing constant.

  A chunk ranked #1 by dense AND #1 by BM25 gets a very high fused score.
  A chunk ranked #1 by only one system still ranks well.
  Weak signals from both systems can combine to surface a useful chunk.

──────────────────────────────────────────────────────────────────────────────
WHY CrossEncoder RERANKING?

  Bi-encoder (SentenceTransformer) encodes query and chunk INDEPENDENTLY.
  → Fast, scalable, but less accurate. It can't see token-level interactions.

  CrossEncoder takes the (query, chunk) PAIR and scores them together.
  → Sees the full interaction between query words and chunk words.
  → Much more accurate, but 10-50x slower.

  Solution: use bi-encoder to get 20 candidates fast, then CrossEncoder
  to rerank those 20 precisely. Best of both worlds.
"""
from typing import Any, Dict, List, Sequence, Tuple

from sentence_transformers import CrossEncoder

from config import DEFAULT_CANDIDATE_K, RERANK_MODEL
from models.schemas import ChunkRecord


# ── RRF ───────────────────────────────────────────────────────────────────────

def rrf_fuse(
    rankings: Sequence[Sequence[str]],
    k       : int = 60,
) -> List[Tuple[str, float]]:
    """
    Merge multiple ranked lists into one using Reciprocal Rank Fusion.

    Args:
        rankings : e.g. [dense_ids_in_order, bm25_ids_in_order]
        k        : smoothing constant (60 is standard)

    Returns:
        Sorted list of (chunk_id, fused_score), highest first.
    """
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ── CrossEncoder Reranker ─────────────────────────────────────────────────────

class Reranker:
    def __init__(self):
        print("Loading reranker model...")
        self.model = CrossEncoder(RERANK_MODEL)
        print("Reranker ready.")

    def rerank(
        self,
        query      : str,
        chunk_ids  : Sequence[str],
        chunk_store: Dict[str, ChunkRecord],
    ) -> List[Tuple[str, float]]:
        """
        Score (query, chunk) pairs with the CrossEncoder.

        Only chunks that exist in chunk_store are scored.
        Returns sorted list of (chunk_id, score), highest first.
        """
        valid_ids = [cid for cid in chunk_ids if cid in chunk_store]
        if not valid_ids:
            return []

        # Build (query, chunk_text) pairs for the CrossEncoder
        pairs  = [[query, chunk_store[cid].text] for cid in valid_ids]
        scores = self.model.predict(pairs)

        reranked = list(zip(valid_ids, [float(s) for s in scores]))
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked