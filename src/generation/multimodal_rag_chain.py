import logging
from langchain_core.messages import HumanMessage
from langchain_google_vertexai import ChatVertexAI
from configs.settings import settings
from src.retrieval.late_interaction import MaxSimRetriever
import base64

logger = logging.getLogger(__name__)

class MultimodalRAGChain:
    """Generation chain that takes page images and query for visual synthesis."""
    
    def __init__(self, retriever: MaxSimRetriever):
        self.retriever = retriever
        self.llm = ChatVertexAI(
            model_name=settings.gemini_model,
            project=settings.gcp_project,
            location=settings.gcp_location,
            temperature=0.0
        )
        
    def generate(self, question: str, manifest: dict, top_k: int = 3) -> str:
        # 1. Retrieve top pages using MaxSim
        top_page_numbers = self.retriever.retrieve_top_pages(question, top_k=top_k)
        
        if not top_page_numbers:
            return "No relevant visual evidence found."
            
        # 2. Get full page images from manifest
        from src.parsers.visual_manifest import get_visual_evidence_for_pages
        visual_pages = get_visual_evidence_for_pages(manifest, top_page_numbers)
        
        # 3. Build multimodal prompt
        message_content = [
            {"type": "text", "text": f"You are a helpful assistant answering questions based on the provided document images.\n\nQuestion: {question}"}
        ]
        
        for page in visual_pages:
            img_path = page["page_image_path"]
            try:
                with open(img_path, "rb") as f:
                    img_b64 = base64.b64encode(f.read()).decode("utf-8")
                
                message_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                })
            except Exception as e:
                logger.error(f"Failed to load image {img_path}: {e}")
                
        message = HumanMessage(content=message_content)
        
        # 4. Generate
        logger.info(f"Generating multimodal answer for: {question}")
        response = self.llm.invoke([message])
        return response.content
