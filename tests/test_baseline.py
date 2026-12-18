"""Unit tests for the streaming baseline pipeline components."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from disentangle import main


class ThreadLoaderTests(unittest.TestCase):
    """Validate the label-free JSONL input contract."""

    def write_input(self, directory: Path, records: list[object]) -> Path:
        input_path = directory / "input.jsonl"
        input_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        return input_path

    def test_malformed_structures_fail_without_successful_output(self) -> None:
        invalid_records = {
            "thread is a list": [],
            "messages is missing": {},
            "messages is empty": {"messages": []},
            "messages is not a list": {"messages": {}},
            "message is not an object": {"messages": ["message"]},
            "text is missing": {"messages": [{"person_id": "person_0"}]},
            "person_id is missing": {"messages": [{"text": "Hello"}]},
            "text is not a string": {
                "messages": [{"text": 3, "person_id": "person_0"}]
            },
            "person_id is not a string": {
                "messages": [{"text": "Hello", "person_id": None}]
            },
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            output_path = directory / "predictions.jsonl"
            for name, record in invalid_records.items():
                with self.subTest(name=name):
                    input_path = self.write_input(directory, [record])
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    with redirect_stdout(stdout), redirect_stderr(stderr):
                        exit_status = main(
                            [
                                f"input_jsonl={input_path}",
                                f"output_json={output_path}",
                            ]
                        )
                    self.assertNotEqual(exit_status, 0)
                    self.assertEqual(stdout.getvalue(), "")
                    self.assertIn("Error:", stderr.getvalue())
                    self.assertIn("line 1", stderr.getvalue())
                    self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
