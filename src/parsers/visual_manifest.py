import json
from pathlib import Path
from typing import Any


def load_visual_manifest(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_visual_evidence_for_pages(
    manifest: dict[str, Any],
    page_numbers: list[int],
) -> list[dict[str, Any]]:
    page_map = {
        int(page["page_number"]): page
        for page in manifest.get("pages", [])
        if "page_number" in page
    }
    matched_pages = []
    for page_number in sorted(set(page_numbers)):
        page = page_map.get(int(page_number))
        if page:
            matched_pages.append(page)
    return matched_pages
