"""Tests for the external-LLM disentanglement components."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

from disentangle import main
from message_disentaglement.llm import (
    CredentialResolver,
    ExternalAPIError,
    LLMSettings,
    LLMTransformer,
    OpenAICompatibleClient,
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


def make_thread(number: int, message_count: int = 4) -> dict[str, Any]:
    """Create a label-free thread with distinguishable message text."""
    return {
        "messages": [
            {
                "text": f"thread-{number}-message-{index}",
                "person_id": "Person_A" if index % 2 == 0 else "Person_B",
            }
            for index in range(message_count)
        ]
    }


class FakeChatClient:
    """Return predefined chat responses and retain conversations."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.responses.pop(0)


class ConcurrentChatClient:
    """Return one partition per input and measure concurrent calls."""

    def __init__(self) -> None:
        self.active = 0
        self.maximum_active = 0
        self.lock = threading.Lock()

    def complete(self, messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        indices = [message["index"] for message in payload["messages"]]
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
        if payload["messages"][0]["text"].startswith("thread-0-"):
            time.sleep(0.05)
        with self.lock:
            self.active -= 1
        return partition([("conversation_0", indices)])


class FailingChatClient:
    """Fail immediately and count calls to test queued-request cancellation."""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]]) -> str:
        del messages
        self.calls += 1
        raise ExternalAPIError("service unavailable")


class FakeResponse:
    """Provide the response attributes used by the HTTP client."""

    def __init__(self, status_code: int, payload: Any = None) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self) -> Any:
        return self.payload


class FakePost:
    """Return predefined HTTP outcomes and retain sanitized test calls."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, **kwargs: Any) -> Any:
        self.calls.append((url, kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class SettingsTests(unittest.TestCase):
    """Check defaults, overrides, and bounded settings."""

    def test_defaults_and_overrides(self) -> None:
        defaults = LLMSettings()
        self.assertEqual(defaults.model, "gpt-6-luna")
        self.assertEqual(defaults.max_concurrent_requests, 32)
        self.assertEqual(defaults.reasoning_effort, "low")

        settings = LLMSettings.from_overrides(
            {
                "llm.model": "other-model",
                "llm.max_concurrent_requests": "4",
                "llm.max_correction_attempts": "2",
                "llm.request_timeout_seconds": "12.5",
                "llm.min_conversations": "1",
                "llm.max_conversations": "5",
            }
        )
        self.assertEqual(settings.model, "other-model")
        self.assertEqual(settings.max_concurrent_requests, 4)
        self.assertEqual(settings.max_correction_attempts, 2)
        self.assertEqual(settings.request_timeout_seconds, 12.5)
        self.assertEqual(settings.min_conversations, 1)
        self.assertEqual(settings.max_conversations, 5)

    def test_invalid_settings_are_rejected(self) -> None:
        cases = (
            {"llm.unknown": "value"},
            {"llm.max_concurrent_requests": "0"},
            {"llm.max_http_attempts": "4"},
            {"llm.max_correction_attempts": "4"},
            {"llm.request_timeout_seconds": "0"},
            {"llm.min_conversations": "3", "llm.max_conversations": "2"},
            {"llm.max_completion_tokens": "not-an-integer"},
            {"llm.temperature": "nan"},
            {"llm.temperature": "inf"},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                LLMSettings.from_overrides(overrides)

    def test_non_finite_temperature_is_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "temperature must be finite"),
            ):
                LLMSettings(temperature=value)

    def test_invalid_template_syntax_is_rejected(self) -> None:
        for key in ("system_prompt_template", "correction_feedback_template"):
            for template in ("Invalid $", "Invalid ${unterminated"):
                with (
                    self.subTest(key=key, template=template),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    LLMSettings(**{key: template})

        settings = LLMSettings(system_prompt_template="Cost $$5 for $speakers")
        self.assertEqual(settings.system_prompt_template, "Cost $$5 for $speakers")


class CredentialResolverTests(unittest.TestCase):
    """Resolve credentials without executing assignment files."""

    def test_default_and_legacy_fallback_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "credentials.sh"
            path.write_text(
                "LLM_API_KEY='file-key'\nCAILA_API_KEY='legacy-file-key'\n",
                encoding="utf-8",
            )
            settings = LLMSettings(api_key_file=str(path))
            cases = (
                (
                    {"LLM_API_KEY": " env-key ", "CAILA_API_KEY": "legacy-env"},
                    "env-key",
                ),
                ({"CAILA_API_KEY": "legacy-env"}, "file-key"),
                ({}, "file-key"),
            )
            for environment, expected in cases:
                with self.subTest(environment=environment, expected=expected):
                    resolver = CredentialResolver(settings, environment)
                    self.assertEqual(resolver.resolve(), expected)

            path.write_text("CAILA_API_KEY='legacy-file-key'\n", encoding="utf-8")
            legacy_environment = CredentialResolver(
                settings, {"CAILA_API_KEY": " legacy-env-key "}
            )
            self.assertEqual(legacy_environment.resolve(), "legacy-env-key")
            legacy_file = CredentialResolver(settings, {})
            self.assertEqual(legacy_file.resolve(), "legacy-file-key")

    def test_unreadable_file_does_not_hide_legacy_environment_fallback(self) -> None:
        settings = LLMSettings(api_key_file="/file/that/does/not/exist")
        resolver = CredentialResolver(settings, {"CAILA_API_KEY": "legacy-key"})
        self.assertEqual(resolver.resolve(), "legacy-key")

    def test_non_utf8_file_does_not_hide_legacy_environment_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "credentials.sh"
            path.write_bytes(b"\xff\xfe\x00invalid-utf8")
            settings = LLMSettings(api_key_file=str(path))
            resolver = CredentialResolver(settings, {"CAILA_API_KEY": "legacy-key"})
            self.assertEqual(resolver.resolve(), "legacy-key")

    def test_custom_environment_name_has_no_legacy_fallback(self) -> None:
        settings = LLMSettings(
            api_key_env="CUSTOM_API_KEY", api_key_file="/file/that/does/not/exist"
        )
        with self.assertRaisesRegex(ValueError, "CUSTOM_API_KEY") as context:
            CredentialResolver(settings, {"CAILA_API_KEY": "legacy-key"}).resolve()
        self.assertNotIn("legacy-key", str(context.exception))

    def test_reads_exported_quoted_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "credentials.sh"
            path.write_text(
                "OTHER_VALUE=untouched\n" "export LLM_API_KEY='file-key' # comment\n",
                encoding="utf-8",
            )
            settings = LLMSettings(api_key_file=str(path))
            resolver = CredentialResolver(settings, {})
            self.assertEqual(resolver.resolve(), "file-key")

    def test_missing_or_invalid_credentials_are_descriptive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = LLMSettings(
                api_key_file=str(Path(temporary_directory) / "missing.sh")
            )
            with self.assertRaisesRegex(ValueError, "CAILA_API_KEY"):
                CredentialResolver(missing, {}).resolve()

            path = Path(temporary_directory) / "invalid.sh"
            path.write_text("LLM_API_KEY='unterminated\n", encoding="utf-8")
            invalid = LLMSettings(api_key_file=str(path))
            with self.assertRaisesRegex(ValueError, "Invalid API key assignment"):
                CredentialResolver(invalid, {}).resolve()


class HttpClientTests(unittest.TestCase):
    """Exercise request payloads and bounded HTTP failure behavior."""

    def test_sends_expected_payload_and_uses_primary_base_url_override(self) -> None:
        response = FakeResponse(
            200, {"choices": [{"message": {"content": "partition"}}]}
        )
        post = FakePost([response])
        settings = LLMSettings(max_http_attempts=1)
        client = OpenAICompatibleClient(
            settings,
            "secret-key",
            environment={
                "LLM_BASE_URL": "https://example.invalid/v1/",
                "OPENAI_BASE_URL": "https://legacy.invalid/v1",
            },
            http_post=post,
        )
        messages = [{"role": "user", "content": "label-free"}]
        self.assertEqual(client.complete(messages), "partition")
        url, kwargs = post.calls[0]
        self.assertEqual(url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(kwargs["json"]["model"], "gpt-6-luna")
        self.assertEqual(kwargs["json"]["reasoning_effort"], "low")
        self.assertEqual(kwargs["json"]["temperature"], 0.0)
        self.assertEqual(kwargs["json"]["max_completion_tokens"], 8000)
        self.assertEqual(kwargs["json"]["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["json"]["messages"], messages)
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret-key")
        self.assertEqual(kwargs["timeout"], 120.0)

    def test_legacy_base_url_override_and_configured_fallback(self) -> None:
        cases = (
            (
                {"LLM_BASE_URL": "", "OPENAI_BASE_URL": "https://legacy.invalid/v1/"},
                "https://config.invalid/v1",
                "https://legacy.invalid/v1/chat/completions",
            ),
            (
                {},
                "https://config.invalid/v1/",
                "https://config.invalid/v1/chat/completions",
            ),
        )
        for environment, configured_url, expected_url in cases:
            with self.subTest(environment=environment):
                response = FakeResponse(
                    200, {"choices": [{"message": {"content": "partition"}}]}
                )
                post = FakePost([response])
                client = OpenAICompatibleClient(
                    LLMSettings(base_url=configured_url, max_http_attempts=1),
                    "secret-key",
                    environment=environment,
                    http_post=post,
                )
                client.complete([])
                self.assertEqual(post.calls[0][0], expected_url)

    def test_forced_unavailability_makes_no_request(self) -> None:
        post = FakePost([])
        client = OpenAICompatibleClient(
            LLMSettings(),
            "secret-key",
            environment={"VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE": "1"},
            http_post=post,
        )
        with self.assertRaisesRegex(ExternalAPIError, "unavailable"):
            client.complete([])
        self.assertEqual(post.calls, [])

    def test_retries_network_rate_limit_and_server_errors(self) -> None:
        outcomes = [
            httpx.ConnectError("network"),
            FakeResponse(429),
            FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}),
        ]
        post = FakePost(outcomes)
        sleeps: list[float] = []
        client = OpenAICompatibleClient(
            LLMSettings(max_http_attempts=3),
            "secret-key",
            environment={},
            http_post=post,
            sleep=sleeps.append,
        )
        self.assertEqual(client.complete([]), "ok")
        self.assertEqual(len(post.calls), 3)
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_non_retryable_and_exhausted_errors_hide_credentials(self) -> None:
        post = FakePost([FakeResponse(400)])
        client = OpenAICompatibleClient(
            LLMSettings(max_http_attempts=3),
            "secret-key",
            environment={},
            http_post=post,
            sleep=lambda _: None,
        )
        with self.assertRaises(ExternalAPIError) as context:
            client.complete([])
        self.assertIn("400", str(context.exception))
        self.assertNotIn("secret-key", str(context.exception))
        self.assertEqual(len(post.calls), 1)

        network_post = FakePost([httpx.TimeoutException("timeout")])
        network_client = OpenAICompatibleClient(
            LLMSettings(max_http_attempts=1),
            "secret-key",
            environment={},
            http_post=network_post,
        )
        with self.assertRaises(ExternalAPIError) as network_context:
            network_client.complete([])
        self.assertNotIn("secret-key", str(network_context.exception))

    def test_invalid_success_envelope_fails(self) -> None:
        post = FakePost([FakeResponse(200, {"choices": []})])
        client = OpenAICompatibleClient(
            LLMSettings(max_http_attempts=1),
            "secret-key",
            environment={},
            http_post=post,
        )
        with self.assertRaisesRegex(ExternalAPIError, "invalid response envelope"):
            client.complete([])


class PartitionTests(unittest.TestCase):
    """Require complete, unique, zero-based message assignments."""

    def test_valid_partition(self) -> None:
        labels = parse_partition(
            partition([("one", [0, 2]), ("two", [1, 3])]), message_count=4
        )
        self.assertEqual(labels, ["one", "two", "one", "two"])

    def test_invalid_partitions(self) -> None:
        cases = {
            "malformed": "{not-json",
            "root schema": json.dumps({"conversations": [], "extra": True}),
            "empty conversations": json.dumps({"conversations": []}),
            "duplicate JSON key": '{"conversations":[],"conversations":[]}',
            "duplicate IDs": partition([("same", [0]), ("same", [1])]),
            "missing": partition([("one", [0])]),
            "duplicate": partition([("one", [0, 0]), ("two", [1])]),
            "out of range": partition([("one", [0, 2])]),
            "boolean": partition([("one", [True, 1])]),
            "non-integer": partition([("one", [0, "1"])]),
            "empty group": partition([("one", []), ("two", [0, 1])]),
        }
        for name, content in cases.items():
            with self.subTest(name=name), self.assertRaises(PartitionError):
                parse_partition(content, message_count=2)


class TransformerTests(unittest.TestCase):
    """Check prompt isolation, correction, ordering, and prediction preservation."""

    def test_valid_response_preserves_messages_and_excludes_other_fields(self) -> None:
        thread = make_thread(0, 2)
        thread["messages"][0]["source_conversation_id"] = "must-not-be-sent"
        client = FakeChatClient([partition([("conversation_0", [0, 1])])])
        transformer = LLMTransformer(client, LLMSettings())
        prediction = transformer.transform(thread)
        self.assertEqual(
            [
                message["predicted_conversation_id"]
                for message in prediction["messages"]
            ],
            ["conversation_0", "conversation_0"],
        )
        for source, predicted in zip(thread["messages"], prediction["messages"]):
            self.assertEqual(predicted["text"], source["text"])
            self.assertEqual(predicted["person_id"], source["person_id"])
        request = client.calls[0]
        self.assertIn("Person_A and Person_B", request[0]["content"])
        self.assertIn("two or three", request[0]["content"])
        self.assertIn("at least 10 messages", request[0]["content"])
        self.assertEqual(
            request[0]["content"],
            "You recover the source conversations in an interleaved message thread.\n"
            "The input contains two or three independent two-person conversations. "
            "Each source conversation contains at least 10 messages. Within each "
            "source conversation, speakers alternate between Person_A and Person_B, "
            "and source message order is preserved in the interleaved sequence.\n"
            "Assign every input message to exactly one source conversation. Use "
            "semantic continuity, question-answer relations, topic, references, and "
            "speaker-turn constraints. Infer the number of conversations.\n"
            'Return only a JSON object with this shape: {"conversations":['
            '{"conversation_id":"conversation_0","message_indices":[0,2]}]}.\n'
            "Use zero-based input indices. Each conversation_id must be unique. "
            "Every input index must occur exactly once across all conversations. "
            "List indices in ascending order. Do not include message text or "
            "explanations in the response.",
        )
        self.assertNotIn("source_conversation_id", request[1]["content"])
        self.assertNotIn("must-not-be-sent", request[1]["content"])

    def test_default_prompt_range_and_speaker_fallback_branches(self) -> None:
        one_speaker = make_thread(0, 2)
        for message in one_speaker["messages"]:
            message["person_id"] = "Person_A"
        three_speakers = make_thread(0, 3)
        for index, person_id in enumerate(("Person_A", "Person_B", "Person_C")):
            three_speakers["messages"][index]["person_id"] = person_id
        fallback_speakers = "the person_id values in each source conversation"
        cases = (
            (
                "exactly",
                LLMSettings(min_conversations=2, max_conversations=2),
                make_thread(0, 2),
                "exactly 2",
                "Person_A and Person_B",
                10,
            ),
            (
                "between",
                LLMSettings(
                    min_conversations=1,
                    max_conversations=4,
                    min_messages_per_conversation=7,
                ),
                make_thread(0, 2),
                "between 1 and 4",
                "Person_A and Person_B",
                7,
            ),
            (
                "one speaker",
                LLMSettings(),
                one_speaker,
                "two or three",
                fallback_speakers,
                10,
            ),
            (
                "three speakers",
                LLMSettings(),
                three_speakers,
                "two or three",
                fallback_speakers,
                10,
            ),
        )
        for name, settings, thread, range_text, speaker_text, minimum in cases:
            with self.subTest(name=name):
                indices = list(range(len(thread["messages"])))
                client = FakeChatClient([partition([("conversation_0", indices)])])
                transformer = LLMTransformer(client, settings)
                transformer.transform(thread)
                prompt = client.calls[0][0]["content"]
                self.assertIn(range_text, prompt)
                self.assertIn(speaker_text, prompt)
                self.assertIn(f"at least {minimum} messages", prompt)

    def test_correction_retry_repairs_missing_index(self) -> None:
        client = FakeChatClient(
            [
                partition([("conversation_0", [0])]),
                partition([("conversation_0", [0, 1])]),
            ]
        )
        transformer = LLMTransformer(client, LLMSettings())
        prediction = transformer.transform(make_thread(0, 2))
        self.assertEqual(len(prediction["messages"]), 2)
        self.assertEqual(len(client.calls), 2)
        retry = client.calls[1]
        self.assertEqual(retry[2]["role"], "assistant")
        self.assertEqual(retry[3]["role"], "user")
        self.assertIn("Missing zero-based indices: [1]", retry[3]["content"])
        self.assertEqual(
            retry[3]["content"],
            "The previous response was invalid. Missing zero-based indices: [1]. "
            "Duplicate indices: []. Reconsider the complete thread and return a "
            "corrected complete JSON partition. Check that every index from 0 "
            "through 1 occurs exactly once.",
        )

    def test_default_correction_prompt_reports_duplicate_indices(self) -> None:
        client = FakeChatClient(
            [
                partition([("conversation_0", [0, 0])]),
                partition([("conversation_0", [0, 1])]),
            ]
        )
        transformer = LLMTransformer(client, LLMSettings())
        transformer.transform(make_thread(0, 2))
        feedback = client.calls[1][3]["content"]
        self.assertIn("Missing zero-based indices: [1]", feedback)
        self.assertIn("Duplicate indices: [0]", feedback)
        self.assertIn("every index from 0 through 1 occurs exactly once", feedback)

    def test_second_invalid_partition_fails(self) -> None:
        client = FakeChatClient(
            [partition([("conversation_0", [0])]), "{still-invalid"]
        )
        transformer = LLMTransformer(client, LLMSettings(max_correction_attempts=1))
        with self.assertRaisesRegex(PartitionError, "after 1 correction attempt"):
            transformer.transform(make_thread(0, 2))
        self.assertEqual(len(client.calls), 2)

    def test_multiple_correction_attempts_can_repair_partition(self) -> None:
        client = FakeChatClient(
            [
                partition([("conversation_0", [0])]),
                partition([("conversation_0", [0])]),
                partition([("conversation_0", [0])]),
                partition([("conversation_0", [0, 1])]),
            ]
        )
        transformer = LLMTransformer(client, LLMSettings())
        prediction = transformer.transform(make_thread(0, 2))
        self.assertEqual(len(prediction["messages"]), 2)
        self.assertEqual(len(client.calls), 4)
        self.assertEqual([len(call) for call in client.calls], [2, 4, 6, 8])

    def test_default_correction_bound_is_enforced(self) -> None:
        client = FakeChatClient(
            [partition([("conversation_0", [0])]) for _ in range(4)]
        )
        transformer = LLMTransformer(client, LLMSettings())
        with self.assertRaisesRegex(PartitionError, "after 3 correction attempts"):
            transformer.transform(make_thread(0, 2))
        self.assertEqual(len(client.calls), 4)

    def test_concurrent_requests_preserve_thread_order(self) -> None:
        client = ConcurrentChatClient()
        transformer = LLMTransformer(client, LLMSettings(max_concurrent_requests=2))
        predictions = transformer.transform_many(
            [make_thread(0), make_thread(1), make_thread(2)]
        )
        self.assertEqual(
            [prediction["messages"][0]["text"] for prediction in predictions],
            [f"thread-{index}-message-0" for index in range(3)],
        )
        self.assertLessEqual(client.maximum_active, 2)
        self.assertGreater(client.maximum_active, 1)

    def test_empty_input_makes_no_requests(self) -> None:
        client = FakeChatClient([])
        transformer = LLMTransformer(client, LLMSettings())
        self.assertEqual(transformer.transform_many([]), [])
        self.assertEqual(client.calls, [])

    def test_failure_cancels_queued_requests(self) -> None:
        client = FailingChatClient()
        transformer = LLMTransformer(client, LLMSettings(max_concurrent_requests=1))
        with self.assertRaisesRegex(ExternalAPIError, "unavailable"):
            transformer.transform_many([make_thread(index) for index in range(20)])
        self.assertEqual(client.calls, 1)


class DefaultCliTests(unittest.TestCase):
    """Verify that the validator-facing default selects the LLM method."""

    def test_default_method_writes_llm_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps(make_thread(0, 2)) + "\n", encoding="utf-8"
            )
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch(
                    "disentangle.OpenAICompatibleClient.complete",
                    return_value=partition([("conversation_0", [0, 1])]),
                ) as complete,
            ):
                status = main(
                    [f"input_jsonl={input_path}", f"output_json={output_path}"]
                )
            self.assertEqual(status, 0)
            complete.assert_called_once()
            prediction = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                prediction["messages"][1]["predicted_conversation_id"],
                "conversation_0",
            )

    def test_invalid_llm_output_leaves_no_prediction_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps(make_thread(0, 2)) + "\n", encoding="utf-8"
            )
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch(
                    "disentangle.OpenAICompatibleClient.complete",
                    return_value=partition([("conversation_0", [0])]),
                ),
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

    def test_unknown_method_and_invalid_llm_settings_leave_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(
                json.dumps(make_thread(0, 2)) + "\n", encoding="utf-8"
            )
            for override in ("method=unknown", "llm.max_concurrent_requests=0"):
                with self.subTest(override=override):
                    status = main(
                        [
                            f"input_jsonl={input_path}",
                            f"output_json={output_path}",
                            override,
                        ]
                    )
                    self.assertEqual(status, 1)
                    self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
