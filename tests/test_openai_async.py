import unittest

from app import (
    build_async_openai_url,
    extract_async_image_result,
    extract_task_id,
)


class OpenAIAsyncHelpersTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
