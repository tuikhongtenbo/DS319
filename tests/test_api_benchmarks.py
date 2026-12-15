"""API boundary and resume tests. All responses are mocked; no paid calls."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.inference import inference_api_benchmarks as api


class ApiBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        Image.new("RGB", (8, 8), "red").save(self.root / "test.jpg")
        Image.new("RGB", (8, 8), "blue").save(self.root / "train.jpg")
        self.rows = [{"id": i, "image": "test.jpg", "question": "Where is the ball?",
                      "options": ["left of", "right of"], "answer": "left of"} for i in range(2)]
        self.args = api.parse_args(["--output-dir", str(self.root / "out"), "--delay", "0"])
        self.prepared = {"rows": self.rows, "image_dir": self.root, "example": None,
                         "provenance": {"data_sha256": api.digest(self.rows)}}

    def response(self, text="left of", finish="stop"):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text),
                                                        finish_reason=finish)],
                               model="gpt-5.4-nano", id="mock-response", usage=None)

    def job(self, client):
        return api.run_job(self.args, "spatialmqa", "gpt", 0, self.prepared,
                           client, "gpt-5.4-nano", "https://example.invalid/v1")

    def test_resume_after_failure_without_duplicate_api_calls(self):
        client = Mock()
        client.chat.completions.create.side_effect = [self.response(), RuntimeError("network")]
        with self.assertRaises(RuntimeError):
            self.job(client)
        folder = self.args.output_dir / "spatialmqa/gpt_0shot"
        self.assertEqual(len(api.read_jsonl(folder / "predictions.jsonl")), 1)
        self.assertFalse(json.loads((folder / "metrics.json").read_text())["complete"])
        client.chat.completions.create.reset_mock(side_effect=True)
        client.chat.completions.create.return_value = self.response("right of")
        result = self.job(client)
        client.chat.completions.create.assert_called_once()
        self.assertEqual(result["metrics"]["accuracy"], 0.5)
        self.assertEqual(len(api.read_jsonl(folder / "predictions.jsonl")), 2)
        client.chat.completions.create.reset_mock()
        self.job(client)
        client.chat.completions.create.assert_not_called()
        self.args.max_tokens += 1
        with self.assertRaisesRegex(ValueError, "Configuration differs"):
            self.job(client)

    def test_empty_or_truncated_output_is_not_a_prediction(self):
        for text, finish in [("", "stop"), ("left", "length")]:
            client = Mock()
            client.chat.completions.create.return_value = self.response(text, finish)
            with self.assertRaisesRegex(ValueError, "empty/non-final"):
                self.job(client)
            folder = self.args.output_dir / "spatialmqa/gpt_0shot"
            self.assertEqual(api.read_jsonl(folder / "predictions.jsonl"), [])

    def test_prompt_does_not_include_query_answer(self):
        row = dict(self.rows[0], answer="SECRET_GOLD")
        messages = api.build_messages(row, self.root)
        self.assertEqual(messages[0]["content"][0]["text"], api.INSTRUCTION + api.query_text(row))
        self.assertNotIn("SECRET_GOLD", json.dumps(messages))
        example = {"text": "TRAINING_LABEL"}
        image = api.encode_image(self.root / "train.jpg")
        messages = api.build_messages(row, self.root, example, image)
        self.assertEqual([x["type"] for x in messages[0]["content"]],
                         ["text", "image_url", "text", "image_url", "text"])
        self.assertNotIn("SECRET_GOLD", json.dumps(messages))

    def test_example_excludes_all_evaluation_images(self):
        train = [dict(self.rows[0]), dict(self.rows[0], id=10, image="train.jpg")]
        train_path = self.root / "train.jsonl"
        train_path.write_text("\n".join(json.dumps(row) for row in train))
        example = api.select_example("spatialmqa", self.rows, train_path, self.root, 42)
        self.assertEqual(example["id"], 10)

    def test_six_job_matrix_never_runs_gemini_spatialmqa(self):
        prepared = {"rows": self.rows}
        with patch.object(api, "prepare_dataset", return_value=prepared), patch.object(api, "OpenAI") as client:
            plan = api.main(["--dry-run"])
        self.assertEqual(len(plan), 6)
        self.assertFalse(any(j["dataset"] == "spatialmqa" and j["provider"] == "gemini" for j in plan))
        client.assert_not_called()

    def test_api_parameters_and_parsing(self):
        gpt = api.request_parameters("gpt", "gpt-5.4-nano", [], self.args)
        self.assertEqual(gpt["max_completion_tokens"], 256)
        self.assertNotIn("max_tokens", gpt)
        gemini = api.request_parameters("gemini", "gemini-3.1-flash-lite", [], self.args)
        self.assertEqual(gemini["max_tokens"], 256)
        self.assertNotIn("reasoning_effort", gemini)
        self.assertEqual(api.spatial_choice("Answer: B.", ["left of", "right of"]), 1)
        self.assertEqual(api.spatial_choice("above", ["on/above", "below"]), 0)
        self.assertIsNone(api.spatial_choice("left of or right of", ["left of", "right of"]))
        self.assertIsNone(api.spatial_choice("", ["left of", "right of"]))

    def test_parallel_requests_preserve_order_and_resume(self):
        self.args.workers = 2
        client = Mock()
        client.chat.completions.create.return_value = self.response()
        result = self.job(client)
        self.assertEqual(result["metrics"]["accuracy"], 1.0)
        folder = self.args.output_dir / "spatialmqa/gpt_0shot"
        self.assertEqual([r["id"] for r in api.read_jsonl(folder / "predictions.jsonl")], [0, 1])
        client.chat.completions.create.reset_mock()
        self.job(client)
        client.chat.completions.create.assert_not_called()

    def test_interrupted_final_write_is_recovered(self):
        path = self.root / "predictions.jsonl"
        path.write_bytes(b'{"id": 1}\n{"id":')
        self.assertEqual(api.read_predictions(path), [{"id": 1}])
        self.assertEqual(path.read_bytes(), b'{"id": 1}\n')
        self.assertEqual(path.with_suffix(".interrupted_tail").read_bytes(), b'{"id":')
        path.write_bytes(b'{"id": 1}')
        self.assertEqual(api.read_predictions(path), [{"id": 1}])
        self.assertTrue(path.read_bytes().endswith(b"\n"))
        path.write_bytes(b'broken\n{"id": 1}\n')
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            api.read_predictions(path)


if __name__ == "__main__":
    unittest.main()
