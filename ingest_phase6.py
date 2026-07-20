import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from configs.settings import settings
from src.parsers.visual_document_parser import VisualDocumentParser


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    logger.info("Starting Phase 6 visual document preprocessing...")
    spec_path = settings.base_dir / "resources" / "documents" / "ifc-annual-report-2024-financials.pdf"
    root_path = settings.base_dir / "ifc-annual-report-2024-financials.pdf"
    pdf_path = spec_path if spec_path.exists() else root_path
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    output_root = settings.processed_data_dir / "phase6_visual"
    parser = VisualDocumentParser(
        output_root=output_root,
        patch_rows=4,
        patch_cols=4,
        render_dpi=144,
    )
    manifest = parser.process_document(pdf_path)
    logger.info("Phase 6 manifest written to %s", manifest["manifest_path"])

    # Embed patches and upload to Qdrant
    logger.info("Embedding patches and uploading to Qdrant ifc_visual_patches collection...")
    from src.embeddings.multimodal_patch_embeddings import MultimodalPatchEmbedder
    from src.retrieval.vector_store import get_qdrant_client, create_visual_collection_if_not_exists
    from qdrant_client.http.models import PointStruct
    import uuid

    embedder = MultimodalPatchEmbedder()
    client = get_qdrant_client()
    create_visual_collection_if_not_exists(client)

    from tqdm import tqdm

    # Flatten patches for the progress bar
    all_patches = []
    for page in manifest.get("pages", []):
        page_number = page.get("page_number")
        for patch in page.get("patches", []):
            all_patches.append((page_number, patch))

    points = []
    for page_number, patch in tqdm(all_patches, desc="Embedding Patches", unit="patch"):
        patch_path = patch.get("patch_image_path")
        patch_id = patch.get("patch_id")
        bbox = patch.get("bbox")
        
        # Embed image patch
        embedding = embedder.embed_image(patch_path)
        
        # Create Qdrant point
        point = PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_OID, str(patch_path))),
            vector=embedding,
            payload={
                "page_number": page_number,
                "patch_id": patch_id,
                "bbox": bbox,
                "patch_image_path": patch_path
            }
        )
        points.append(point)

    if points:
        batch_size = 50
        for i in range(0, len(points), batch_size):
            client.upsert(
                collection_name="ifc_visual_patches",
                points=points[i:i + batch_size]
            )
        logger.info(f"Uploaded {len(points)} patches to ifc_visual_patches collection.")
    else:
        logger.warning("No patches found to embed.")

if __name__ == "__main__":
    main()
