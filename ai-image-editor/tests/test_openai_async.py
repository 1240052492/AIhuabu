import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import (
    IMAGE_TIMEOUT,
    build_async_openai_url,
    extract_async_image_result,
    extract_task_id,
    normalize_openai_base_url,
)


class OpenAIAsyncHelpersTest(unittest.TestCase):
    def test_image_timeout_is_ten_minutes(self):
        self.assertEqual(IMAGE_TIMEOUT, 600)

    def test_build_async_openai_url_trims_slashes(self):
        self.assertEqual(
            build_async_openai_url("https://example.com/api/v1/", "images/generations/async"),
            "https://example.com/api/v1/images/generations/async",
        )

    def test_extract_task_id_accepts_common_fields(self):
        self.assertEqual(extract_task_id({"task_id": "task-1"}), "task-1")
        self.assertEqual(extract_task_id({"id": "task-2"}), "task-2")

    def test_extract_async_image_result_reads_nested_output(self):
        result = extract_async_image_result(
            {
                "status": "completed",
                "output": {
                    "data": [
                        {
                            "b64_json": "abc123",
                        }
                    ]
                },
            }
        )
        self.assertEqual(result, {"type": "base64", "mime": "image/png", "data": "abc123"})

    def test_extract_async_image_result_reads_standard_openai_response(self):
        result = extract_async_image_result({"data": [{"url": "https://example.com/image.png"}]})
        self.assertEqual(result, {"type": "url", "data": "https://example.com/image.png"})

    def test_normalize_openai_base_url_adds_v1_for_bare_domain(self):
        self.assertEqual(normalize_openai_base_url("https://aksearch.site"), "https://aksearch.site/v1")
        self.assertEqual(normalize_openai_base_url("https://aksearch.site/v1"), "https://aksearch.site/v1")


if __name__ == "__main__":
    unittest.main()
