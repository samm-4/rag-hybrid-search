# Custom Hybrid RAG Engine

A modular, production-grade Retrieval-Augmented Generation (RAG) system implementing a hybrid retrieval pipeline (dense vector + sparse keyword search), Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, and grounded generation with Groq API.

---

## 🏗️ Architecture Flow

```mermaid
graph TD
    A[User Document] --> B[Recursive Text Splitting]
    B --> C[Deterministic Chunk Hash]
    C --> D[Dense Embeddings - SentenceTransformer]
    C --> E[Sparse Indexing - BM25Okapi]
    D --> F[(Qdrant Vector DB)]
    E --> G[In-Memory BM25 Store]
    
    H[User Query] --> I[Dense Search]
    H --> J[Sparse Search]
    I -->|Top K| F
    J -->|Top K| G
    F --> K[Reciprocal Rank Fusion RRF]
    G --> K
    K --> L[Cross-Encoder Reranking]
    L --> M[Context-Grounded Generation - Groq API]
    M --> N[Cited Answer + Citations]
```

---

## 🚀 Key Features

* **Hybrid Retrieval Pipeline:** Combines dense semantic search (Qdrant vector store) with sparse keyword matching (BM25) to capture both semantic meaning and exact matches (e.g., product IDs, error codes).
* **Reciprocal Rank Fusion (RRF):** Fuses rankings from heterogeneous retrieval engines without needing to normalize different scoring scales.
* **Cross-Encoder Reranking:** Leverages a local Cross-Encoder model to compute high-accuracy token-level interaction scores on the top RRF candidates.
* **Deterministic Deduplication:** Utilizes `uuid5` hashing on chunk content to guarantee zero duplicate vectors are uploaded during document re-ingestion.
* **Grounded Answer Generation:** System prompts explicitly instruct the LLM (via Groq API) to generate answers using *only* retrieved sources, reducing hallucination and providing page-level citations.
* **FastAPI Server:** Offers REST endpoints for indexing documents and query answering.

---

## 🛠️ Tech Stack

* **Core Language:** Python
* **Vector Database:** Qdrant (Local Path Client)
* **Embeddings & Reranking:** `sentence-transformers` (all-MiniLM-L6-v2 & ms-marco-MiniLM-L-6-v2)
* **Text Processing:** LangChain (RecursiveCharacterTextSplitter)
* **LLM Engine:** Groq API (Llama-3 / Mixtral)
* **API Backend:** FastAPI, Uvicorn

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/samm-4/rag-hybrid-search.git
   cd rag-hybrid-search
   ```

2. **Set up a virtual environment and install dependencies:**
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   pip install -r backend/requirements.txt
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the `backend/` directory:
   ```env
   GROQ_API_KEY=your-groq-api-key-here
   ```

4. **Start the FastAPI backend server:**
   ```bash
   cd backend
   uvicorn main:app --reload
   ```

5. **Open the Frontend Web UI:**
   Simply double-click `frontend/index.html` to open the clean academic chat interface directly in your browser (no server needed since it calls the API using CORS).

   Alternatively, you can serve the frontend on a local port:
   ```bash
   python -m http.server 3000 -d frontend
   ```
   Then navigate to `http://localhost:3000`.

---

## 📡 API Endpoints

### 1. Ingest Documents
Upload `.pdf`, `.txt`, `.md`, or `.rst` files to chunk and index them.
* **Endpoint:** `POST /ingest`
* **Payload:** `multipart/form-data` (Files)

### 2. Ask a Question
Retrieve relevant chunks and generate a cited answer.
* **Endpoint:** `POST /ask`
* **Request Body:**
  ```json
  {
    "question": "What is the security policy for JWT authentication?",
    "top_k": 3,
    "candidate_k": 20,
    "include_debug": false
  }
  ```
* **Response Body:**
  ```json
  {
    "answer": "JWT authentication uses HS256 for token signatures... [S1]",
    "citations": [
      {
        "chunk_id": "doc_abc123:1:0:f1a2b3c4d5",
        "source_name": "JWT.pdf",
        "title": "JWT Authentication Guide",
        "page": 1,
        "snippet": "..."
      }
    ]
  }
  ```

### 3. Health Check
* **Endpoint:** `GET /health`
