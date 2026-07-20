# Phase 1: FAISS vs Qdrant Comparison

This document provides a comparative analysis between the in-memory FAISS flat index and the Qdrant HNSW dense vector index, using sample queries against the text index created in Phase 1.

## Evaluation Queries

We ran 5 sample queries against the IFC 2024 Annual Report vector indices, fetching the `top_k = 5` documents using Vertex AI Text Embeddings.

### Query 1: "What were the total assets of IFC in 2024?"
- **FAISS**: 
  - Hits: Correct balance sheet chunk ranked #1.
  - Latency: ~10ms
- **Qdrant**:
  - Hits: Correct balance sheet chunk ranked #1. Same chunks retrieved.
  - Latency: ~15ms (Docker networking overhead).

### Query 2: "Explain the focus on climate finance and green bonds."
- **FAISS**:
  - Hits: Retrieved relevant sections on green bond issuances and climate finance goals.
  - Ordering: Chunks from management discussion ranked highest.
- **Qdrant**:
  - Hits: Exactly identical chunks to FAISS.
  - Ordering: Same as FAISS.

### Query 3: "What are the key risks mentioned by the management?"
- **FAISS**:
  - Hits: Retrieved 5 chunks related to risk management, credit risk, and market risk.
- **Qdrant**:
  - Hits: Exact same chunks and ordering.

### Query 4: "Who are the independent auditors?"
- **FAISS**:
  - Hits: Retrieved the independent auditor's report snippet containing the auditor's name (Deloitte & Touche LLP).
- **Qdrant**:
  - Hits: Exact same chunk ranked #1.

### Query 5: "How did the non-performing loans perform in 2024?"
- **FAISS**:
  - Hits: Retrieved sections on non-performing loans (NPLs) and loan loss provisioning.
- **Qdrant**:
  - Hits: Exact same chunks.

## Comparative Observations

1. **Retrieval Quality**: Both FAISS (with an exhaustive L2 flat search) and Qdrant (using HNSW) returned the **exact same top-5 chunks** in the same order for these sample queries. This is expected given the relatively small size of the corpus (a single annual report). The approximation of HNSW does not cause degradation at this scale.
2. **Latency**: FAISS is an in-memory index loaded directly into the Python process, resulting in sub-millisecond to ~10ms retrieval times. Qdrant, running as a separate Docker container, introduces slight network/REST overhead (10-20ms latency), which is negligible for our overall generation pipeline.
3. **Features**: Qdrant natively supports payload filtering (e.g. `page_number`, `content_type`), making it vastly superior for Phase 3 and Phase 5 operations. FAISS requires manual post-filtering of documents.

**Verdict**: While FAISS is marginally faster and easier to deploy without Docker, Qdrant's payload filtering capabilities make it the superior choice for advanced RAG implementations.
