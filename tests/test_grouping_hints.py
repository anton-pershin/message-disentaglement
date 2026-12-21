"""Tests for optional grouping constraints in input threads."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest import mock

import message_disentaglement
from disentangle import main
from message_disentaglement.baseline import assign_conversation, validate_thread
from message_disentaglement.llm import (
    LLMSettings,
    LLMTransformer,
    PartitionError,
    parse_partition,
)


def partition(groups: list[tuple[str, list[int]]]) -> str:
    """Serialize conversation groups as a model response."""
    return json.dumps(
        {
            "conversations": [
                {"conversation_id": name, "message_indices": indices}
                for name, indices in groups
            ]
        }
    )


def make_thread(message_count: int = 4) -> dict[str, Any]:
    """Create a thread whose optional hints can be set by each test."""
    return {
        "messages": [
            {"text": f"Message {index}", "person_id": f"Person_{index % 2}"}
            for index in range(message_count)
        ]
    }


def hint_respect_rate(
    threads: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> float:
    """Measure intact groups using only consumer-visible input and output."""
    total = 0
    intact = 0
    for thread, prediction in zip(threads, predictions, strict=True):
        for group in thread.get("hints", []):
            total += 1
            predicted_ids = {
                prediction["messages"][index]["predicted_conversation_id"]
                for index in group
            }
            intact += len(predicted_ids) == 1
    if total == 0:
        raise ValueError("Hint-respect rate requires at least one hint group")
    return 100.0 * intact / total


class FakeChatClient:
    """Return predefined chat responses and retain prompt conversations."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.responses.pop(0)


def repair_split(
    thread: dict[str, Any], first_response: str, settings: LLMSettings | None = None
) -> tuple[FakeChatClient, dict[str, Any]]:
    """Return a fake client and prediction after one split-hint correction."""
    repaired = partition([("merged", list(range(len(thread["messages"]))))])
    client = FakeChatClient([first_response, repaired])
    prediction = LLMTransformer(client, settings or LLMSettings()).transform(thread)
    return client, prediction


def split_hint_message_data(feedback: str) -> list[dict[str, Any]]:
    """Decode the JSON message data embedded in split-hint feedback."""
    marker = "Split grouping hint messages: "
    serialized = feedback.split(marker, maxsplit=1)[1]
    data, _ = json.JSONDecoder().raw_decode(serialized)
    return data


class ThreadValidationTests(unittest.TestCase):
    """Check the shared optional-hints input contract."""

    def test_validate_thread_accepts_optional_hints(self) -> None:
        valid_hints = (
            None,
            [],
            [[0, 2], [1, 3]],
            [[0]],
            [[0, 0, 2]],
            [[0, 1], [1, 2]],
        )
        for hints in valid_hints:
            with self.subTest(hints=hints):
                thread = make_thread()
                if hints is not None:
                    thread["hints"] = hints
                self.assertIs(validate_thread(thread, "Fixture location"), thread)

    def test_validate_thread_rejects_malformed_hints(self) -> None:
        invalid_hints = (
            None,
            {},
            "hints",
            [[]],
            ["not-a-group"],
            [[-1]],
            [[4]],
            [[True]],
            [[1.0]],
            [["1"]],
        )
        for hints in invalid_hints:
            with self.subTest(hints=hints):
                thread = make_thread()
                thread["hints"] = hints
                with self.assertRaisesRegex(ValueError, "Fixture location.*hints"):
                    validate_thread(thread, "Fixture location")

    def test_malformed_jsonl_hints_fail_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            thread = make_thread()
            thread["hints"] = [[0, 4]]
            input_path.write_text(json.dumps(thread) + "\n", encoding="utf-8")
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                status = main(
                    [f"input_jsonl={input_path}", f"output_json={output_path}"]
                )
            self.assertEqual(status, 1)
            self.assertIn("line 1", stderr.getvalue())
            self.assertIn("hints", stderr.getvalue())
            self.assertFalse(output_path.exists())

    def test_malformed_in_memory_hints_fail_before_external_setup(self) -> None:
        thread = make_thread()
        thread["hints"] = [[False]]
        with (
            mock.patch("message_disentaglement.api.CredentialResolver") as resolver,
            mock.patch(
                "message_disentaglement.api.OpenAICompatibleClient"
            ) as client_type,
        ):
            with self.assertRaisesRegex(ValueError, "Thread 0.*hints"):
                message_disentaglement.disentangle_threads([thread], LLMSettings())
        resolver.assert_not_called()
        client_type.assert_not_called()


class PartitionTests(unittest.TestCase):
    """Check same-conversation constraints after structural validation."""

    def test_intact_merged_and_overlapping_hints_are_accepted(self) -> None:
        cases = (
            (
                [[0, 2], [1, 3]],
                partition([("one", [0, 2]), ("two", [1, 3])]),
                ["one", "two", "one", "two"],
            ),
            (
                [[0, 1], [2, 3]],
                partition([("merged", [0, 1, 2, 3])]),
                ["merged"] * 4,
            ),
            (
                [[0, 1], [1, 2]],
                partition([("joined", [0, 1, 2]), ("other", [3])]),
                ["joined", "joined", "joined", "other"],
            ),
        )
        for hints, content, expected in cases:
            with self.subTest(hints=hints):
                self.assertEqual(
                    parse_partition(content, message_count=4, hints=hints), expected
                )

    def test_split_hints_are_rejected_and_named(self) -> None:
        content = partition([("one", [0, 1]), ("two", [2, 3])])
        with self.assertRaisesRegex(PartitionError, r"\[0, 2\]"):
            parse_partition(content, message_count=4, hints=[[0, 2]])
        with self.assertRaises(PartitionError) as context:
            parse_partition(content, message_count=4, hints=[[0, 2], [1, 3]])
        self.assertIn("[0, 2]", str(context.exception))
        self.assertIn("[1, 3]", str(context.exception))


class TransformerTests(unittest.TestCase):
    """Check initial guidance, correction, and unchanged output."""

    def test_initial_prompt_states_hints_and_output_excludes_them(self) -> None:
        thread = make_thread()
        thread["hints"] = [[0, 2], [1, 3]]
        client = FakeChatClient([partition([("merged", [0, 1, 2, 3])])])
        transformer = LLMTransformer(client, LLMSettings())
        prediction = transformer.transform(thread)
        prompt = client.calls[0][0]["content"]
        self.assertIn("[[0, 2], [1, 3]]", prompt)
        self.assertIn("same conversation", prompt)
        self.assertIn("not conversation IDs", prompt)
        self.assertEqual(list(prediction), ["messages"])
        self.assertNotIn("hints", prediction)
        self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)

    def test_new_prompt_placeholders_are_supported(self) -> None:
        settings = LLMSettings(
            system_prompt_template="Constraints:$grouping_hints",
            correction_feedback_template="Correction:$split_hints",
        )
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        client = FakeChatClient(
            [
                partition([("one", [0]), ("two", [1])]),
                partition([("together", [0, 1])]),
            ]
        )
        prediction = LLMTransformer(client, settings).transform(thread)
        self.assertIn("[[0, 1]]", client.calls[0][0]["content"])
        self.assertIn("[[0, 1]]", client.calls[1][3]["content"])
        self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)

    def test_default_correction_names_split_hint_and_can_repair_it(self) -> None:
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        client = FakeChatClient(
            [
                partition([("one", [0]), ("two", [1])]),
                partition([("together", [0, 1])]),
            ]
        )
        prediction = LLMTransformer(client, LLMSettings()).transform(thread)
        self.assertEqual(len(client.calls), 2)
        feedback = client.calls[1][3]["content"]
        self.assertIn("Split grouping hints: [[0, 1]]", feedback)
        self.assertIn("must stay in the same conversation", feedback)
        self.assertEqual(
            split_hint_message_data(feedback),
            [
                {
                    "indices": [0, 1],
                    "messages": [
                        {
                            "index": 0,
                            "person_id": "Person_0",
                            "text": "Message 0",
                        },
                        {
                            "index": 1,
                            "person_id": "Person_1",
                            "text": "Message 1",
                        },
                    ],
                }
            ],
        )
        self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)

    def test_correction_quotes_multiple_and_overlapping_split_groups(self) -> None:
        thread = make_thread(4)
        thread["hints"] = [[0, 2], [2, 3], [1, 3]]
        split = partition([("one", [0, 3]), ("two", [1]), ("three", [2])])
        client, prediction = repair_split(thread, split)
        feedback = client.calls[1][3]["content"]
        groups = split_hint_message_data(feedback)
        self.assertEqual(
            [group["indices"] for group in groups], [[0, 2], [2, 3], [1, 3]]
        )
        self.assertEqual(
            [[message["index"] for message in group["messages"]] for group in groups],
            [[0, 2], [2, 3], [1, 3]],
        )
        for group in groups:
            for message in group["messages"]:
                source = thread["messages"][message["index"]]
                self.assertEqual(message["person_id"], source["person_id"])
                self.assertEqual(message["text"], source["text"])
        self.assertEqual(groups[0]["messages"][1], groups[1]["messages"][0])
        self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)

    def test_correction_truncates_text_and_preserves_json_content(self) -> None:
        thread = make_thread(6)
        texts = [
            "a" * 199,
            "b" * 200,
            "c" * 201,
            "Я🙂" * 150,
            'Quote " and slash \\ and line\nbreak',
            "",
        ]
        for message, text in zip(thread["messages"], texts, strict=True):
            message["text"] = text
        thread["hints"] = [list(range(6))]
        split = partition([("one", [0, 2, 4]), ("two", [1, 3, 5])])
        client, _ = repair_split(thread, split)
        feedback = client.calls[1][3]["content"]
        messages = split_hint_message_data(feedback)[0]["messages"]
        self.assertEqual(messages[0]["text"], texts[0])
        self.assertEqual(messages[1]["text"], texts[1])
        self.assertEqual(messages[2]["text"], "c" * 197 + "...")
        self.assertEqual(messages[3]["text"], texts[3][:197] + "...")
        self.assertEqual(messages[4]["text"], texts[4])
        self.assertEqual(messages[5]["text"], "")
        self.assertTrue(all(len(message["text"]) <= 200 for message in messages))
        self.assertIn("Я🙂", feedback)
        self.assertIn("\\n", feedback)

    def test_correction_deduplicates_repeated_indices_in_message_list(self) -> None:
        thread = make_thread(3)
        thread["hints"] = [[0, 2, 0]]
        split = partition([("one", [0, 1]), ("two", [2])])
        client, _ = repair_split(thread, split)
        group = split_hint_message_data(client.calls[1][3]["content"])[0]
        self.assertEqual(group["indices"], [0, 2, 0])
        self.assertEqual([message["index"] for message in group["messages"]], [0, 2])

    def test_structural_failure_with_hints_keeps_split_placeholder_empty(self) -> None:
        settings = LLMSettings(correction_feedback_template="Correction:$split_hints")
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        client = FakeChatClient(
            [partition([("one", [0])]), partition([("merged", [0, 1])])]
        )
        LLMTransformer(client, settings).transform(thread)
        self.assertEqual(client.calls[1][3]["content"], "Correction:")

    def test_custom_correction_template_without_split_placeholder_is_unchanged(
        self,
    ) -> None:
        settings = LLMSettings(
            correction_feedback_template=(
                "Repair through $last_message_index; missing $missing_indices"
            )
        )
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        split = partition([("one", [0]), ("two", [1])])
        client, _ = repair_split(thread, split, settings)
        self.assertEqual(client.calls[1][3]["content"], "Repair through 1; missing []")

    def test_persistent_split_exhausts_correction_attempts(self) -> None:
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        client = FakeChatClient(
            [partition([("one", [0]), ("two", [1])]) for _ in range(2)]
        )
        transformer = LLMTransformer(client, LLMSettings(max_correction_attempts=1))
        with self.assertRaises(PartitionError) as context:
            transformer.transform(thread)
        self.assertIn("after 1 correction attempt", str(context.exception))
        self.assertIn("[[0, 1]]", str(context.exception))
        self.assertNotIn("Split grouping hint messages", str(context.exception))
        self.assertEqual(len(client.calls), 2)

    def test_hint_respect_rate_is_computable_for_diagnostic_splits(self) -> None:
        thread = make_thread(2)
        thread["hints"] = [[0, 1]]
        prediction = assign_conversation(thread)
        self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)
        prediction["messages"][1]["predicted_conversation_id"] = "split"
        self.assertEqual(hint_respect_rate([thread], [prediction]), 0.0)


class CliTests(unittest.TestCase):
    """Check persisted schema and strict failure behavior."""

    def test_baseline_cli_accepts_hints_without_copying_them_to_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            thread = make_thread(2)
            thread["hints"] = [[0, 1]]
            input_path.write_text(json.dumps(thread) + "\n", encoding="utf-8")
            status = main(
                [
                    "method=baseline",
                    f"input_jsonl={input_path}",
                    f"output_json={output_path}",
                ]
            )
            prediction = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertEqual(list(prediction), ["messages"])
            self.assertEqual(hint_respect_rate([thread], [prediction]), 100.0)

    def test_final_split_leaves_no_prediction_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            thread = make_thread(2)
            thread["hints"] = [[0, 1]]
            input_path.write_text(json.dumps(thread) + "\n", encoding="utf-8")
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch(
                    "disentangle.OpenAICompatibleClient.complete",
                    return_value=partition([("one", [0]), ("two", [1])]),
                ),
                redirect_stderr(io.StringIO()),
            ):
                status = main(
                    [
                        f"input_jsonl={input_path}",
                        f"output_json={output_path}",
                        "llm.max_correction_attempts=0",
                    ]
                )
            self.assertEqual(status, 1)
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
