import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.parsers.visual_manifest import load_visual_manifest, get_visual_evidence_for_pages


class VisualManifestTests(unittest.TestCase):
    def test_get_visual_evidence_for_pages_returns_matching_pages(self):
        with TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            manifest_path = tmp_path / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "pages": [
                            {
                                "page_number": 4,
                                "page_image_path": "/tmp/page_004.png",
                                "patches": [
                                    {"patch_id": "page_004_r0_c0", "patch_image_path": "/tmp/p1.png"},
                                    {"patch_id": "page_004_r0_c1", "patch_image_path": "/tmp/p2.png"},
                                ],
                            },
                            {
                                "page_number": 8,
                                "page_image_path": "/tmp/page_008.png",
                                "patches": [
                                    {"patch_id": "page_008_r0_c0", "patch_image_path": "/tmp/p3.png"},
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            manifest = load_visual_manifest(manifest_path)
            evidence = get_visual_evidence_for_pages(manifest, [8, 4, 99])

            self.assertEqual([item["page_number"] for item in evidence], [4, 8])
            self.assertEqual(evidence[0]["page_image_path"], "/tmp/page_004.png")
            self.assertEqual(len(evidence[0]["patches"]), 2)


if __name__ == "__main__":
    unittest.main()
