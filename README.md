# IFC Annual Report Multimodal RAG

## 🚀 Quick Start Guide

### Prerequisites
Before you begin, ensure you have:
- **Python 3.10+** installed
- **Docker Desktop** installed and running (for the Qdrant database)
- **Google Cloud Platform (GCP)** account with Vertex AI API enabled and `Vertex AI User` role granted
- A **GCP Service Account Key** (`gcp-key.json`) placed in the project root
- The source document: `ifc-annual-report-2024-financials.pdf` placed in the project root (or under `resources/documents/`)
- (Optional) **Langfuse** account for observability tracking

### How to Start

1. **Clone the Repository**:
   ```bash
   git clone <your-repo-url>
   cd Rag_project
   ```

2. **Create & Activate Environment**:
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     pip install -r requirements.txt
     ```
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```

3. **Configure Environment Variables & GCP Key**:
   - Create a `.env` file in the root directory (see sample below).
   - Place your service account JSON key file as `gcp-key.json` in the root folder.

4. **Start the Vector Database**:
   ```bash
   docker compose up -d
   ```

5. **Run Data Ingestion** *(Required on first run)*:
   ```bash
   # Standard text, table, and BM25 ingestion
   python ingest.py

   # (Optional) Phase 6 ColPali visual patch preprocessing
   python ingest_phase6.py
   ```

6. **Launch the Streamlit App**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

### How to Use
- Open the provided Streamlit URL in your browser (usually `http://localhost:8501`).
- **Standard RAG**: Type a question about the IFC Annual Report in the chat box to retrieve text-based answers.
- **Advanced Controls**: Use the sidebar to switch between vector stores (FAISS, Qdrant, BM25) or toggle features like Reranking, Multi-hop, and Agent Mode.
- **Visual RAG (Phase 6)**: Enable the "Phase 6 Visual Retrieval" toggle in the sidebar to query charts and tables using Gemini's native multimodal vision capabilities.

---

A modular Retrieval-Augmented Generation (RAG) project for querying the **IFC Annual Report 2024** with text, tables, images, and an experimental Phase 6 visual-document pipeline.

## Overview

This project evolves step by step from a basic text RAG system into a richer multimodal pipeline:

- **Phase 1**: Text RAG with PDF parsing, chunking, embeddings, and answer generation
- **Phase 2**: Evaluation with RAGAS and LLM-as-a-Judge
- **Phase 3**: Hybrid retrieval with BM25, dense search, metadata filters, and reranking
- **Phase 4**: Semantic caching and multi-hop retrieval
- **Phase 5**: Multimodal support for tables and images
- **Phase 6**: ColPali-style multimodal RAG with MaxSim late-interaction retrieval over image patches and multimodal generation

The current app uses **Streamlit** for the UI, **Google Vertex AI / Gemini** for generation and embeddings, and **FAISS + Qdrant + BM25** for retrieval.

## Project Structure

```text
Rag_project/
├── app/
│   └── streamlit_app.py
├── configs/
│   └── settings.py
├── data/
│   ├── evaluation/
│   ├── indices/
│   ├── processed/
│   └── qdrant_storage/
├── src/
│   ├── embeddings/
│   ├── evaluation/
│   ├── generation/
│   ├── parsers/
│   └── retrieval/
├── tests/
├── ingest.py
├── ingest_phase6.py
├── evaluate.py
├── phase1.md ... phase6.md
└── requirements.txt
```

## Core Features

- PDF parsing with **PyMuPDF** and **pdfplumber**
- Dense vector search with **FAISS** and **Qdrant**
- Sparse retrieval with **BM25**
- Optional reranking with a cross-encoder
- Streamlit chat UI with retrieval controls and chunk inspection
- Table summarization and image captioning for multimodal retrieval
- Session-scoped semantic cache
- Evaluation dashboard with RAGAS and judge-based scoring
- Phase 6 ColPali-style visual retrieval:
  - render pages to images and split into fixed-grid patches
  - embed patches with Vertex AI multimodal embeddings
  - MaxSim late-interaction retrieval over patch vectors in Qdrant
  - multimodal generation using retrieved page images + Gemini

## Requirements

- Python 3.10+
- A Google Cloud project with Vertex AI enabled
- A service account key for Vertex AI access
- Optional: Docker, if you want to run Qdrant as a server

## Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
GCP_PROJECT=your-gcp-project
GCP_LOCATION=us-central1
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=text-embedding-004
GOOGLE_APPLICATION_CREDENTIALS=gcp-key.json
QDRANT_URL=http://localhost:6333
QDRANT_MODE=server
TEXT_COLLECTION_NAME=ifc_text

# Optional: Langfuse Tracing & Observability
LANGFUSE_PUBLIC_KEY=pk-lf-your-public-key
LANGFUSE_SECRET_KEY=sk-lf-your-secret-key
LANGFUSE_HOST=https://cloud.langfuse.com
```

Place your Google service account key at `gcp-key.json`, or update `GOOGLE_APPLICATION_CREDENTIALS` to point to your key file.

## Running Qdrant

If you want to use Qdrant in server mode:

```bash
docker compose up -d
```

If you prefer local-file Qdrant mode, set:

```env
QDRANT_MODE=local
```

## Ingestion

### Standard RAG ingestion

Build the text/table/image retrieval assets:

```bash
python ingest.py
```

This creates:

- FAISS index
- Qdrant collection
- BM25 document store

### Phase 6 visual preprocessing

Build the page-image and patch assets, embed them, and upload to Qdrant:

```bash
python ingest_phase6.py
```

This writes rendered pages, patch crops, and a manifest under:

```text
data/processed/phase6_visual/
```

## Running the App

Start the Streamlit interface:

```bash
streamlit run app/streamlit_app.py
```

### Current UI capabilities

- Choose retrieval backend:
  - FAISS
  - Qdrant
  - BM25
  - Hybrid (Qdrant + BM25)
- Enable:
  - cross-encoder reranking
  - multi-hop retrieval
  - agent mode (function calling)
  - **Phase 6 Visual Retrieval** — ColPali-style MaxSim retrieval over image patches with multimodal generation
- Apply metadata filters:
  - page range
  - content type (`text`, `table`, `image`)
- Inspect retrieved chunks used for the final answer
- View Phase 6 visual evidence (page images and patch crops)

## Evaluation

Run the evaluation pipeline:

```bash
python evaluate.py
```

Optional flags:

```bash
python evaluate.py --skip-ragas
python evaluate.py --skip-judge
python evaluate.py --top-k 8
```

Generated files are written to:

```text
data/evaluation/
```

## Phase Documents

The implementation roadmap for each project stage is documented in:

- [phase1.md](./phase1.md)
- [phase2.md](./phase2.md)
- [phase3.md](./phase3.md)
- [phase4.md](./phase4.md)
- [phase5.md](./phase5.md)
- [phase6.md](./phase6.md)

## Important Notes

- `.env` and `gcp-key.json` should never be committed.
- `data/indices/`, `data/qdrant_storage/`, `data/processed/`, and local caches are machine-specific artifacts and are ignored by default.
- Phase 6 is fully wired: patches are embedded with Vertex AI multimodal embeddings, stored in Qdrant, retrieved via MaxSim late-interaction scoring, and fed to a multimodal Gemini generation chain. Enable the "Phase 6 Visual Retrieval" toggle in the sidebar to use it.

## Multi_Model-RAG