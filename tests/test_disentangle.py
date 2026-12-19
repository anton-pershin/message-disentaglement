"""End-to-end tests for the disentangle.py command-line entry point."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINT = ROOT / "disentangle.py"


class DisentangleCliTests(unittest.TestCase):
    """Exercise the public validator-facing invocation contract."""

    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(ENTRY_POINT), *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_assigns_single_message_and_writes_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps({"messages": [{"text": "Hello", "person_id": "person_0"}]})
                + "\n",
                encoding="utf-8",
            )

            result = self.run_cli(
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(output_path.read_text(encoding="utf-8")),
                {
                    "messages": [
                        {
                            "text": "Hello",
                            "person_id": "person_0",
                            "predicted_conversation_id": "conversation_0",
                        }
                    ]
                },
            )

    def test_assigns_every_message_in_two_threads_in_input_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            threads = [
                {
                    "messages": [
                        {"text": "First", "person_id": "person_1"},
                        {"text": "Первый ответ", "person_id": "person_0"},
                        {"text": "Third", "person_id": "person_1"},
                    ]
                },
                {
                    "messages": [
                        {"text": "別のスレッド", "person_id": "person_7"},
                        {"text": "Last", "person_id": "person_8"},
                    ]
                },
            ]
            input_path.write_text(
                "".join(
                    json.dumps(thread, ensure_ascii=False) + "\n" for thread in threads
                ),
                encoding="utf-8",
            )

            result = self.run_cli(
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            predictions = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(predictions), 2)
            for thread, prediction in zip(threads, predictions, strict=True):
                self.assertEqual(list(prediction), ["messages"])
                self.assertEqual(len(prediction["messages"]), len(thread["messages"]))
                for message, predicted in zip(
                    thread["messages"], prediction["messages"], strict=True
                ):
                    self.assertEqual(predicted["text"], message["text"])
                    self.assertEqual(predicted["person_id"], message["person_id"])
                    self.assertEqual(
                        predicted["predicted_conversation_id"], "conversation_0"
                    )
                    self.assertEqual(
                        list(predicted),
                        ["text", "person_id", "predicted_conversation_id"],
                    )

    def test_creates_parent_directories_and_reports_output_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "nested" / "results" / "predictions.jsonl"
            input_path.write_text(
                '{"messages": [{"text": "Hello", "person_id": "person_0"}]}\n',
                encoding="utf-8",
            )

            result = self.run_cli(
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output_path.is_file())
            self.assertEqual(result.stdout, f"{output_path}\n")

    def test_rejects_missing_and_empty_required_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "output.jsonl"
            cases = {
                "missing input and output": (),
                "missing output": (f"input_jsonl={input_path}",),
                "missing input": (f"output_json={output_path}",),
                "empty input": ("input_jsonl=", f"output_json={output_path}"),
                "empty output": (f"input_jsonl={input_path}", "output_json="),
            }
            for name, arguments in cases.items():
                with self.subTest(name=name):
                    result = self.run_cli(*arguments)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("Error:", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertRegex(result.stderr, r"input_jsonl|output_json")

    def test_malformed_json_reports_line_and_leaves_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                '{"messages": [{"text": "Valid", "person_id": "person_0"}]}\n'
                "{not-json}\n",
                encoding="utf-8",
            )

            result = self.run_cli(
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("Error:", result.stderr)
            self.assertIn("line 2", result.stderr)
            self.assertIn("JSON", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(output_path.exists())

    def test_rejects_unreadable_input_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            unreadable_inputs = {
                "missing": directory / "missing.jsonl",
                "directory": directory,
            }
            for name, input_path in unreadable_inputs.items():
                with self.subTest(name=name):
                    output_path = directory / f"{name}-predictions.jsonl"
                    result = self.run_cli(
                        f"input_jsonl={input_path}",
                        f"output_json={output_path}",
                        "method=baseline",
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(result.stdout, "")
                    self.assertIn("Error: Unable to read input", result.stderr)
                    self.assertIn(str(input_path), result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertFalse(output_path.exists())

    def test_supports_additional_hydra_style_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                '{"messages": [{"text": "Hello", "person_id": "person_0"}]}\n',
                encoding="utf-8",
            )

            result = self.run_cli(
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
                "hydra.job.chdir=False",
                "+experiment=validator_default",
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, f"{output_path}\n")
            self.assertTrue(output_path.is_file())

    def test_repeated_runs_produce_byte_identical_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                '{"messages": [{"text": "Héllo", "person_id": "person_0"}]}\n'
                '{"messages": [{"text": "世界", "person_id": "person_1"}]}\n',
                encoding="utf-8",
            )
            arguments = (
                f"input_jsonl={input_path}",
                f"output_json={output_path}",
                "method=baseline",
            )

            first_result = self.run_cli(*arguments)
            self.assertEqual(first_result.returncode, 0, first_result.stderr)
            first_bytes = output_path.read_bytes()
            second_result = self.run_cli(*arguments)
            self.assertEqual(second_result.returncode, 0, second_result.stderr)

            self.assertEqual(output_path.read_bytes(), first_bytes)


if __name__ == "__main__":
    unittest.main()
