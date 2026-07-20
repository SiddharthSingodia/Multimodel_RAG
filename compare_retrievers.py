import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.retrieval.vector_store import VectorStoreManager, get_qdrant_client

logging.basicConfig(level=logging.ERROR)

def compare_retrievers():
    vm = VectorStoreManager()
    print("Loading FAISS...")
    faiss_store = vm.load_faiss_store()
    
    print("Loading Qdrant...")
    client = get_qdrant_client()
    qdrant_store = vm.load_qdrant_store(client=client)

    queries = [
        "What is the net income of IFC in 2024?",
        "How much was invested in climate related projects?",
        "What are the main risks mentioned in the report?",
        "Who is the CEO of IFC?",
        "Summarize the financial highlights for the year."
    ]

    top_k = 3
    print(f"\n--- Comparing Top-{top_k} retrieval ---")

    for i, q in enumerate(queries, 1):
        print(f"\n\n[{i}] Query: {q}")
        print("=" * 80)
        
        faiss_docs = faiss_store.similarity_search(q, k=top_k)
        qdrant_docs = qdrant_store.similarity_search(q, k=top_k)
        
        print(f"{'FAISS RESULTS':<40} | {'QDRANT RESULTS':<40}")
        print("-" * 80)
        for j in range(top_k):
            f_content = faiss_docs[j].page_content[:32].replace('\n', ' ') if j < len(faiss_docs) else ""
            q_content = qdrant_docs[j].page_content[:32].replace('\n', ' ') if j < len(qdrant_docs) else ""
            
            f_page = faiss_docs[j].metadata.get("page_number", "?") if j < len(faiss_docs) else ""
            q_page = qdrant_docs[j].metadata.get("page_number", "?") if j < len(qdrant_docs) else ""
            
            f_str = f"Pg {f_page}: {f_content}..." if f_content else ""
            q_str = f"Pg {q_page}: {q_content}..." if q_content else ""
            
            print(f"{f_str:<40} | {q_str:<40}")

if __name__ == "__main__":
    compare_retrievers()
