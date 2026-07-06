"""
test_rag.py
-----------
A simple script to run the RAG pipeline directly without starting the FastAPI server.
This is perfect for testing, debugging, and understanding the codebase flow.
"""
from pathlib import Path
from main import engine

def main():
    # 1. Reuse the RAG Engine initialized during import to avoid duplicate Qdrant lock
    # (main.py creates a global 'engine' instance at import time)

    # 2. Define the document to ingest
    pdf_path = Path("docs/JWT.pdf")
    if not pdf_path.exists():
        print(f"Error: Could not find document at {pdf_path.resolve()}")
        return

    print(f"\n--- 1. Ingesting {pdf_path.name} ---")
    ingest_result = engine.ingest_paths([pdf_path])
    print("Ingestion Result:")
    print(ingest_result)

    # 3. Define a query
    query = "How does JSON Web Token signature work?"
    print(f"\n--- 2. Retrieving chunks for query: '{query}' ---")
    
    # Let's run retrieve directly to inspect raw rankings
    retrieval_debug = engine.retrieve(query, candidate_k=10)
    
    print("\n[A] Dense Search Results (top 5):")
    for cid, score in retrieval_debug["dense"][:5]:
        chunk = engine.lexical.chunk_store.get(cid)
        text_snippet = chunk.text[:80].replace('\n', ' ') if chunk else "[Not in lexical store]"
        print(f"  - ID: {cid} | Score: {score:.4f} | Snippet: {text_snippet}...")

    print("\n[B] Lexical Search (BM25) Results (top 5):")
    for cid, score in retrieval_debug["lexical"][:5]:
        chunk = engine.lexical.chunk_store.get(cid)
        text_snippet = chunk.text[:80].replace('\n', ' ') if chunk else "[Not in lexical store]"
        print(f"  - ID: {cid} | Score: {score:.4f} | Snippet: {text_snippet}...")

    print("\n[C] Fused Results (Reciprocal Rank Fusion) (top 5):")
    for cid, score in retrieval_debug["fused"][:5]:
        chunk = engine.lexical.chunk_store.get(cid)
        text_snippet = chunk.text[:80].replace('\n', ' ') if chunk else "[Not in lexical store]"
        print(f"  - ID: {cid} | Score: {score:.4f} | Snippet: {text_snippet}...")

    print("\n[D] Reranked Results (Cross-Encoder) (top 5):")
    for cid, score in retrieval_debug["reranked"][:5]:
        chunk = engine.lexical.chunk_store.get(cid)
        text_snippet = chunk.text[:80].replace('\n', ' ') if chunk else "[Not in lexical store]"
        print(f"  - ID: {cid} | Score: {score:.4f} | Snippet: {text_snippet}...")

    # 4. Generate the grounded answer
    print(f"\n--- 3. Generating grounded answer from Groq ---")
    try:
        response = engine.answer(query, top_k=3, candidate_k=10)
        print("\n=== Answer ===")
        print(response.answer)
        print("\n=== Citations ===")
        for i, citation in enumerate(response.citations, start=1):
            print(f"[{i}] {citation.source_name} (Page {citation.page})")
            print(f"    Snippet: {citation.snippet.strip()}...")
    except Exception as e:
        print(f"Error during generation: {e}")

if __name__ == "__main__":
    main()
