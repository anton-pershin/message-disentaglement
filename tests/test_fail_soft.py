"""Tests for opt-in per-thread failure isolation in library batch calls."""

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

import message_disentaglement
from disentangle import main
from message_disentaglement.llm import (
    ExternalAPIError,
    LLMSettings,
    LLMTransformer,
    OpenAICompatibleClient,
    PartitionError,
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


def make_thread(label: str) -> dict[str, Any]:
    """Create a two-message thread whose text selects a fake response."""
    return {
        "messages": [
            {
                "text": f"{label}-message-{index}",
                "person_id": "Person_A" if index == 0 else "Person_B",
            }
            for index in range(2)
        ]
    }


class RoutingChatClient:
    """Route responses by thread text and measure concurrent execution."""

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self.delays = {} if delays is None else delays
        self.calls: list[str] = []
        self.active = 0
        self.maximum_active = 0
        self.lock = threading.Lock()

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[1]["content"])
        label = payload["messages"][0]["text"].split("-message-", 1)[0]
        with self.lock:
            self.calls.append(label)
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        try:
            delay = self.delays.get(label)
            if delay is not None:
                time.sleep(delay)
            if label == "partition":
                return partition([("conversation_0", [0])])
            if label == "external":
                raise ExternalAPIError("service unavailable")
            if label == "internal":
                raise RuntimeError("unexpected internal defect")
            return partition([("conversation_0", [0, 1])])
        finally:
            with self.lock:
                self.active -= 1


class FailSoftResultTests(unittest.TestCase):
    """Verify ordered public results and distinguishable expected errors."""

    def setUp(self) -> None:
        self.settings = LLMSettings(
            max_concurrent_requests=3,
            max_correction_attempts=0,
            max_http_attempts=1,
        )

    def test_public_mixed_batch_preserves_positions_types_and_messages(self) -> None:
        threads = [
            make_thread(label)
            for label in ("first", "partition", "third", "external", "fifth")
        ]
        client = RoutingChatClient()
        with mock.patch(
            "message_disentaglement.api.OpenAICompatibleClient",
            return_value=client,
        ):
            results = message_disentaglement.disentangle_threads(
                threads,
                self.settings,
                api_key="secret-test-key",
                environment={},
                fail_soft=True,
            )

        self.assertEqual(len(results), len(threads))
        self.assertCountEqual(
            client.calls, ["first", "partition", "third", "external", "fifth"]
        )
        for index, result in enumerate(results):
            self.assertIsInstance(result, message_disentaglement.ThreadResult)
            self.assertEqual(result.thread_index, index)
            if index in (1, 3):
                self.assertIsNone(result.prediction)
                self.assertIsNotNone(result.error)
                self.assertIn(f"Thread {index}:", str(result.error))
            else:
                self.assertIsNone(result.error)
                self.assertIsNotNone(result.prediction)
                for source, predicted in zip(
                    threads[index]["messages"],
                    result.prediction["messages"],
                    strict=True,
                ):
                    self.assertEqual(predicted["text"], source["text"])
                    self.assertEqual(predicted["person_id"], source["person_id"])
                    self.assertEqual(
                        predicted["predicted_conversation_id"], "conversation_0"
                    )

        self.assertIsInstance(results[1].error, PartitionError)
        self.assertIn("after 0 correction attempts", str(results[1].error))
        self.assertIsInstance(results[3].error, ExternalAPIError)
        self.assertIn("service unavailable", str(results[3].error))
        self.assertNotIn("secret-test-key", str(results[3].error))
        self.assertNotIn("Authorization", str(results[3].error))
        with self.assertRaises(FrozenInstanceError):
            results[0].thread_index = 10

    def test_all_success_and_result_invariant(self) -> None:
        client = RoutingChatClient()
        transformer = LLMTransformer(client, self.settings)
        results = transformer.transform_many(
            [make_thread("zero"), make_thread("one")], fail_soft=True
        )
        self.assertEqual([result.thread_index for result in results], [0, 1])
        for result in results:
            self.assertIsNotNone(result.prediction)
            self.assertIsNone(result.error)

        prediction = results[0].prediction
        with self.assertRaisesRegex(ValueError, "exactly one"):
            message_disentaglement.ThreadResult(thread_index=0)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            message_disentaglement.ThreadResult(
                thread_index=0,
                prediction=prediction,
                error=ExternalAPIError("invalid combination"),
            )

    def test_concurrent_fail_soft_completion_is_bounded_and_ordered(self) -> None:
        client = RoutingChatClient(
            delays={"slow": 0.08, "partition": 0.04, "external": 0.02}
        )
        transformer = LLMTransformer(
            client, LLMSettings(max_concurrent_requests=2, max_correction_attempts=0)
        )
        results = transformer.transform_many(
            [
                make_thread("slow"),
                make_thread("partition"),
                make_thread("external"),
                make_thread("last"),
            ],
            fail_soft=True,
        )

        self.assertEqual([result.thread_index for result in results], [0, 1, 2, 3])
        self.assertCountEqual(client.calls, ["slow", "partition", "external", "last"])
        self.assertLessEqual(client.maximum_active, 2)
        self.assertGreater(client.maximum_active, 1)
        self.assertIsNotNone(results[0].prediction)
        self.assertIsInstance(results[1].error, PartitionError)
        self.assertIsInstance(results[2].error, ExternalAPIError)
        self.assertIsNotNone(results[3].prediction)

    def test_empty_input_returns_no_results_or_requests(self) -> None:
        client = RoutingChatClient()
        with mock.patch(
            "message_disentaglement.api.OpenAICompatibleClient",
            return_value=client,
        ):
            results = message_disentaglement.disentangle_threads(
                [], self.settings, api_key="test-key", fail_soft=True
            )
        self.assertEqual(results, [])
        self.assertEqual(client.calls, [])


class FailSoftBoundaryTests(unittest.TestCase):
    """Retain fail-hard, setup, and unexpected-exception boundaries."""

    def setUp(self) -> None:
        self.settings = LLMSettings(max_correction_attempts=0)

    def test_default_and_explicit_false_return_predictions_or_raise(self) -> None:
        for fail_soft in (None, False):
            with self.subTest(fail_soft=fail_soft):
                successful_client = RoutingChatClient()
                arguments = {} if fail_soft is None else {"fail_soft": fail_soft}
                with mock.patch(
                    "message_disentaglement.api.OpenAICompatibleClient",
                    return_value=successful_client,
                ):
                    predictions = message_disentaglement.disentangle_threads(
                        [make_thread("success")],
                        self.settings,
                        api_key="test-key",
                        **arguments,
                    )
                self.assertIsInstance(predictions[0], dict)

                failing_client = RoutingChatClient()
                with mock.patch(
                    "message_disentaglement.api.OpenAICompatibleClient",
                    return_value=failing_client,
                ):
                    with self.assertRaisesRegex(PartitionError, "Thread 0"):
                        message_disentaglement.disentangle_threads(
                            [make_thread("partition")],
                            self.settings,
                            api_key="test-key",
                            **arguments,
                        )

    def test_transformer_default_and_explicit_false_propagate_api_error(self) -> None:
        for fail_soft in (None, False):
            with self.subTest(fail_soft=fail_soft):
                transformer = LLMTransformer(RoutingChatClient(), self.settings)
                arguments = {} if fail_soft is None else {"fail_soft": fail_soft}
                with self.assertRaisesRegex(ExternalAPIError, "Thread 0"):
                    transformer.transform_many([make_thread("external")], **arguments)

    def test_malformed_input_fails_before_credentials_or_client(self) -> None:
        with (
            mock.patch("message_disentaglement.api.CredentialResolver") as resolver,
            mock.patch(
                "message_disentaglement.api.OpenAICompatibleClient"
            ) as client_type,
        ):
            with self.assertRaisesRegex(ValueError, "Thread 1"):
                message_disentaglement.disentangle_threads(
                    [make_thread("valid"), {"messages": []}],
                    self.settings,
                    fail_soft=True,
                )
        resolver.assert_not_called()
        client_type.assert_not_called()

    def test_invalid_settings_fail_before_inference(self) -> None:
        settings = LLMSettings()
        settings.extra_body_parameters["messages"] = "invalid-override"
        with self.assertRaisesRegex(ValueError, "reserved request field 'messages'"):
            message_disentaglement.disentangle_threads(
                [make_thread("valid")],
                settings,
                api_key="test-key",
                environment={},
                fail_soft=True,
            )

    def test_missing_credentials_fail_before_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings = LLMSettings(
                api_key_file=str(Path(temporary_directory) / "missing.sh")
            )
            with self.assertRaisesRegex(ValueError, "API keys"):
                message_disentaglement.disentangle_threads(
                    [make_thread("valid")],
                    settings,
                    environment={},
                    fail_soft=True,
                )

    def test_unexpected_internal_error_propagates(self) -> None:
        transformer = LLMTransformer(RoutingChatClient(), self.settings)
        with self.assertRaisesRegex(RuntimeError, "unexpected internal defect"):
            transformer.transform_many([make_thread("internal")], fail_soft=True)

    def test_returned_http_error_hides_credentials_and_authorization(self) -> None:
        secret = "secret-test-key"
        settings = LLMSettings(max_http_attempts=1)
        post = mock.Mock(side_effect=httpx.ConnectError("network"))
        client = OpenAICompatibleClient(
            settings, secret, environment={}, http_post=post
        )
        results = LLMTransformer(client, settings).transform_many(
            [make_thread("external-http")], fail_soft=True
        )
        error = results[0].error
        self.assertIsInstance(error, ExternalAPIError)
        self.assertIn("Thread 0:", str(error))
        self.assertNotIn(secret, str(error))
        self.assertNotIn("Authorization", str(error))
        self.assertNotIn("Bearer", str(error))
        post.assert_called_once()


class FailSoftCliCompatibilityTests(unittest.TestCase):
    """Prove that the CLI never opts into per-thread result collection."""

    def test_forced_external_unavailability_retains_cli_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps(make_thread("valid")) + "\n", encoding="utf-8"
            )
            stderr = io.StringIO()
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch.dict(
                    os.environ, {"VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE": "1"}
                ),
                redirect_stderr(stderr),
            ):
                status = main(
                    [f"input_jsonl={input_path}", f"output_json={output_path}"]
                )
            self.assertEqual(status, 1)
            self.assertIn("Thread 0:", stderr.getvalue())
            self.assertIn("External inference API is unavailable", stderr.getvalue())
            self.assertFalse(output_path.exists())

    def test_cli_transformer_call_uses_default_fail_hard_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps(make_thread("valid")) + "\n", encoding="utf-8"
            )
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch("disentangle.OpenAICompatibleClient"),
                mock.patch("disentangle.LLMTransformer") as transformer_type,
                mock.patch("disentangle.write_predictions", return_value=output_path),
            ):
                transformer_type.return_value.transform_many.return_value = []
                status = main(
                    [f"input_jsonl={input_path}", f"output_json={output_path}"]
                )
            self.assertEqual(status, 0)
            call = transformer_type.return_value.transform_many.call_args
            self.assertEqual(call.kwargs, {})
            self.assertEqual(len(call.args), 1)
            self.assertEqual(len(call.args[0]), 1)


if __name__ == "__main__":
    unittest.main()
