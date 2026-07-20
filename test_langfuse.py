import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

load_dotenv()

from src.retrieval.bm25_store import BM25Manager
from src.generation.rag_chain import RAGPipeline

logging.basicConfig(level=logging.INFO)

def test_langfuse():
    print("Loading BM25 index...")
    bm25 = BM25Manager().load_bm25_store()
    bm25.k = 2
    
    print("Initializing RAGPipeline with Langfuse tracing...")
    pipeline = RAGPipeline(bm25)
    
    # We use a unique question to ensure it doesn't hit semantic cache and actually calls the LLM
    import uuid
    question = f"What was the net income of IFC in 2024? Ignore cache: {uuid.uuid4().hex}"
    
    print(f"Generating answer for: '{question}'")
    answer = pipeline.generate(question)
    
    print(f"\n--- Output Answer ---\n{answer}\n---------------------")
    print("\n✅ Generation complete. If Langfuse is configured correctly in .env, the trace should now be visible in your Langfuse Dashboard.")

if __name__ == "__main__":
    test_langfuse()
