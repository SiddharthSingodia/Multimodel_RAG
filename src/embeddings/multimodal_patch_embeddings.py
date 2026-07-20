import logging
from typing import List
from vertexai.vision_models import MultiModalEmbeddingModel, Image
from configs.settings import settings

logger = logging.getLogger(__name__)

class MultimodalPatchEmbedder:
    """Embeds image patches and text queries into a shared multimodal space."""
    
    def __init__(self, model_name: str = "multimodalembedding"):
        # Uses Vertex AI vision models for multimodal embeddings
        # Requires GOOGLE_APPLICATION_CREDENTIALS to be set.
        try:
            self.model = MultiModalEmbeddingModel.from_pretrained(model_name)
        except Exception as e:
            logger.error(f"Could not load MultiModalEmbeddingModel: {e}")
            self.model = None

    def embed_image(self, image_path: str) -> List[float]:
        """Embeds a single image patch."""
        if not self.model:
            return [0.0] * 1408 # default dimension for multimodalembedding
        try:
            image = Image.load_from_file(image_path)
            embeddings = self.model.get_embeddings(image=image)
            return embeddings.image_embedding
        except Exception as e:
            logger.warning(f"Failed to embed image {image_path}: {e}")
            return [0.0] * 1408

    def embed_query(self, text: str) -> List[float]:
        """Embeds a text query into the same space as images."""
        if not self.model:
            return [0.0] * 1408
        try:
            embeddings = self.model.get_embeddings(contextual_text=text)
            return embeddings.text_embedding
        except Exception as e:
            logger.warning(f"Failed to embed text: {e}")
            return [0.0] * 1408
