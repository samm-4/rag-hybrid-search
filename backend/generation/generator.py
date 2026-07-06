
"""
generation/generator.py
------------------------
Assembles the grounded prompt and calls the Groq LLM to generate an answer.

Key design decisions here:
  - The LLM is explicitly told to answer ONLY from the provided sources.
  - Each chunk is labeled [S1], [S2] ... so the model can cite them inline.
  - If sources are insufficient, the model is told to say so — not hallucinate.

Why "grounded" generation?
  Naive LLM calls hallucinate freely.
  By restricting the LLM to only what's in the retrieved chunks,
  we get answers that are accurate, traceable, and correctable.
  This is the whole point of RAG.
"""
from typing import Any, Dict, List

from groq import Groq

from config import GROQ_API_KEY, GROQ_MODEL, MAX_CONTEXT_CHUNKS
from models.schemas import AskResponse, Citation, ChunkRecord


class Generator:
    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set. Add it to your .env file.")
        self.client = Groq(api_key=GROQ_API_KEY)

    def generate(
        self,
        question   : str,
        chunks     : List[ChunkRecord],
        debug_info : Dict[str, Any] | None = None,
        include_debug: bool = False,
    ) -> AskResponse:
        """
        Build context → assemble prompt → call LLM → return AskResponse.
        """
        # Enforce hard cap to prevent token overflow
        chunks = chunks[:MAX_CONTEXT_CHUNKS]

        # ── Build context blocks ────────────────────────────────────────────
        # Each chunk is formatted with its source metadata.
        # Labels like [S1], [S2] let the LLM cite specific sources inline.
        context_blocks = []
        citations      = []

        for i, chunk in enumerate(chunks, start=1):
            label = f"[S{i}]"
            block = (
                f"{label}\n"
                f"Source  : {chunk.source_name}\n"
                f"Title   : {chunk.title}\n"
                f"Section : {chunk.section or 'N/A'}\n"
                f"Page    : {chunk.page if chunk.page is not None else 'N/A'}\n"
                f"Text:\n{chunk.text}"
            )
            context_blocks.append(block)
            citations.append(Citation(
                chunk_id    = chunk.chunk_id,
                source_name = chunk.source_name,
                title       = chunk.title,
                section     = chunk.section,
                page        = chunk.page,
                snippet     = chunk.text[:280],
            ))

        context = "\n\n---\n\n".join(context_blocks)

        # ── System prompt ───────────────────────────────────────────────────
        # Explicit grounding instruction reduces hallucination significantly.
        system_prompt = (
            "You are a precise RAG assistant. "
            "Answer using ONLY the provided sources below. "
            "Cite sources inline using labels like [S1], [S2]. "
            "If the sources don't contain enough information, say exactly what's missing. "
            "Do NOT invent facts not present in the sources."
        )

        # ── User message ────────────────────────────────────────────────────
        user_message = (
            f"Question:\n{question}\n\n"
            f"Sources:\n{context}\n\n"
            "Write a concise, technically accurate answer. "
            "End with a 'Sources used:' line listing which [S#] labels you drew from."
        )

        # ── LLM call ────────────────────────────────────────────────────────
        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.2,   # low temp = more factual, less creative
            max_tokens=1024,
        )

        answer = response.choices[0].message.content

        return AskResponse(
            answer    = answer,
            citations = citations,
            debug     = debug_info if include_debug else None,
        )