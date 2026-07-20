import logging
from typing import List, Dict
from qdrant_client import QdrantClient
from src.embeddings.multimodal_patch_embeddings import MultimodalPatchEmbedder

logger = logging.getLogger(__name__)

class MaxSimRetriever:
    """Implements ColPali-style MaxSim retrieval over image patches."""
    
    def __init__(self, client: QdrantClient, embedder: MultimodalPatchEmbedder):
        self.client = client
        self.embedder = embedder
        self.collection_name = "ifc_visual_patches"

    def retrieve_top_pages(self, query: str, top_k: int = 3) -> List[int]:
        """
        Embeds the query, retrieves the most similar patches, 
        and scores pages by MaxSim (maximum similarity of any patch belonging to that page).
        """
        query_embedding = self.embedder.embed_query(query)
        
        if not self.client.collection_exists(self.collection_name):
            logger.warning(f"Collection {self.collection_name} does not exist.")
            return []

        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k * 5,  # get more patches to find top pages
            with_payload=True
        ).points
        
        # Aggregate by page_number using MaxSim
        page_scores: Dict[int, float] = {}
        for hit in search_result:
            page_num = hit.payload.get("page_number")
            if page_num is not None:
                if page_num not in page_scores or hit.score > page_scores[page_num]:
                    page_scores[page_num] = hit.score
                    
        # Sort by MaxSim descending
        sorted_pages = sorted(page_scores.items(), key=lambda x: x[1], reverse=True)
        return [page for page, score in sorted_pages[:top_k]]
