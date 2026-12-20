"""Tests for YAML configuration and programmatic library use."""

import importlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest import mock

import yaml

import message_disentaglement
from disentangle import main
from message_disentaglement.configuration import load_configuration
from message_disentaglement.llm import LLMSettings

ROOT = Path(__file__).resolve().parents[1]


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


def make_thread() -> dict[str, Any]:
    """Create a two-message label-free thread."""
    return {
        "messages": [
            {"text": "First", "person_id": "Person_A"},
            {"text": "Second", "person_id": "Person_B"},
        ]
    }


class FakeChatClient:
    """Return predefined responses and retain prompt conversations."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.responses.pop(0)


class ConfigurationTests(unittest.TestCase):
    """Check single-source defaults, loading, merging, and import isolation."""

    def write_config(self, directory: Path, values: dict[str, Any]) -> Path:
        path = directory / "custom.yaml"
        path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
        return path

    def test_yaml_is_the_single_source_of_default_settings(self) -> None:
        configuration = load_configuration()
        self.assertEqual(asdict(LLMSettings()), configuration["llm"])
        self.assertEqual(configuration["llm"]["api_key_env"], "LLM_API_KEY")

    def test_each_load_returns_independent_mutable_data(self) -> None:
        first = load_configuration()
        first["llm"]["model"] = "changed-locally"
        second = load_configuration()
        self.assertNotEqual(second["llm"]["model"], "changed-locally")

    def test_custom_file_and_hydra_style_override_precedence(self) -> None:
        values = deepcopy(load_configuration())
        values["llm"]["base_url"] = "https://file.invalid/v1"
        values["llm"]["model"] = "file-model"
        values["llm"]["temperature"] = 0.1
        values["llm"]["system_prompt_template"] = "File prompt for $speakers"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = self.write_config(Path(temporary_directory), values)
            configuration = load_configuration(
                {
                    "llm.model": "cli-model",
                    "+llm.temperature": "0.25",
                    "+experiment": "validator_default",
                },
                path,
            )
            settings = LLMSettings.from_config(configuration)
            loaded_from_file = LLMSettings.from_file(path)

        self.assertEqual(settings.base_url, "https://file.invalid/v1")
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.temperature, 0.25)
        self.assertEqual(settings.system_prompt_template, "File prompt for $speakers")
        self.assertEqual(configuration["experiment"], "validator_default")
        self.assertEqual(loaded_from_file.model, "file-model")
        self.assertEqual(loaded_from_file.temperature, 0.1)

    def test_malformed_configuration_is_descriptive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "invalid.yaml"
            path.write_text("llm: [unterminated\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unable to parse configuration"):
                load_configuration(config_path=path)
            path.write_text("- not-a-root-mapping\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must contain a mapping"):
                load_configuration(config_path=path)

    def test_main_rejects_missing_and_empty_required_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            cases = {
                "missing input": ([f"output_json={output_path}"], "input_jsonl"),
                "missing output": ([f"input_jsonl={input_path}"], "output_json"),
                "empty input": (
                    ["input_jsonl=", f"output_json={output_path}"],
                    "input_jsonl",
                ),
                "empty output": (
                    [f"input_jsonl={input_path}", "output_json="],
                    "output_json",
                ),
            }
            for name, (arguments, expected_key) in cases.items():
                with self.subTest(name=name):
                    stderr = io.StringIO()
                    with redirect_stderr(stderr):
                        status = main(arguments)
                    self.assertEqual(status, 1)
                    self.assertIn(expected_key, stderr.getvalue())
                    self.assertIn("Missing or empty", stderr.getvalue())
                    self.assertFalse(output_path.exists())

    def test_package_import_does_not_load_configuration(self) -> None:
        with mock.patch(
            "message_disentaglement.configuration.load_configuration"
        ) as load:
            importlib.reload(message_disentaglement)
        load.assert_not_called()

    def test_cli_loads_yaml_then_applies_ordinary_and_plus_overrides(self) -> None:
        values = deepcopy(load_configuration())
        values["llm"]["base_url"] = "https://file.invalid/v1"
        values["llm"]["model"] = "file-model"
        values["llm"]["max_concurrent_requests"] = 8
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            config_path = self.write_config(directory, values)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(json.dumps(make_thread()) + "\n", encoding="utf-8")
            with (
                mock.patch(
                    "disentangle.CredentialResolver.resolve", return_value="test-key"
                ),
                mock.patch("disentangle.OpenAICompatibleClient") as client_type,
            ):
                client_type.return_value.complete.return_value = partition(
                    [("conversation_0", [0, 1])]
                )
                status = main(
                    [
                        f"input_jsonl={input_path}",
                        f"output_json={output_path}",
                        "llm.model=cli-model",
                        "+llm.max_concurrent_requests=2",
                        "llm.reasoning_effort=null",
                        "+llm.max_completion_tokens=",
                        "llm.extra_body_parameters.chat_template_kwargs.enable_thinking=false",
                        "+llm.extra_body_parameters.max_tokens=4096",
                    ],
                    config_path=config_path,
                )
            settings = client_type.call_args.args[0]

        self.assertEqual(status, 0)
        self.assertIsInstance(settings, LLMSettings)
        self.assertEqual(settings.base_url, "https://file.invalid/v1")
        self.assertEqual(settings.model, "cli-model")
        self.assertEqual(settings.max_concurrent_requests, 2)
        self.assertIsNone(settings.reasoning_effort)
        self.assertIsNone(settings.max_completion_tokens)
        self.assertEqual(
            settings.extra_body_parameters,
            {
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": 4096,
            },
        )

    def test_default_config_path_does_not_depend_on_current_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_path = directory / "input.jsonl"
            output_path = directory / "predictions.jsonl"
            input_path.write_text(json.dumps(make_thread()) + "\n", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "disentangle.py"),
                    "method=baseline",
                    f"input_jsonl={input_path}",
                    f"output_json={output_path}",
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output_path.is_file())


class ProgrammaticUseTests(unittest.TestCase):
    """Run in-memory disentanglement with explicit or resolved credentials."""

    def test_explicit_key_and_custom_prompts_and_provider(self) -> None:
        settings = LLMSettings(
            base_url="https://provider.invalid/v1",
            model="provider-model",
            min_conversations=1,
            max_conversations=2,
            min_messages_per_conversation=4,
            system_prompt_template=(
                "Custom $conversation_range; minimum "
                "$min_messages_per_conversation; speakers $speakers"
            ),
            correction_feedback_template=(
                "Correct missing $missing_indices; duplicates $duplicate_indices; "
                "last $last_message_index"
            ),
        )
        client = FakeChatClient(
            [
                partition([("conversation_0", [0, 0])]),
                partition([("conversation_0", [0, 1])]),
            ]
        )
        environment = {"LLM_BASE_URL": "https://environment.invalid/v1"}
        with (
            mock.patch(
                "message_disentaglement.api.OpenAICompatibleClient",
                return_value=client,
            ) as client_type,
            mock.patch("message_disentaglement.api.CredentialResolver") as resolver,
        ):
            predictions = message_disentaglement.disentangle_threads(
                [make_thread()],
                settings,
                api_key="explicit-test-key",
                environment=environment,
            )

        client_type.assert_called_once_with(
            settings, "explicit-test-key", environment=environment
        )
        resolver.assert_not_called()
        self.assertEqual(
            client.calls[0][0]["content"],
            "Custom between 1 and 2; minimum 4; speakers Person_A and Person_B",
        )
        self.assertEqual(
            client.calls[1][3]["content"],
            "Correct missing [1]; duplicates [0]; last 1",
        )
        self.assertEqual(
            predictions[0]["messages"][1]["predicted_conversation_id"],
            "conversation_0",
        )

    def test_invalid_template_placeholder_is_descriptive_before_execution(self) -> None:
        for key in ("system_prompt_template", "correction_feedback_template"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, f"{key}.*unsupported"):
                    settings = LLMSettings(**{key: "Invalid $unsupported"})
                    message_disentaglement.disentangle_threads(
                        [], settings, api_key="explicit-test-key"
                    )

    def test_malformed_in_memory_threads_fail_before_credentials_or_http(self) -> None:
        invalid_threads = {
            "missing messages": {},
            "empty messages": {"messages": []},
            "message is not an object": {"messages": ["invalid"]},
            "non-string text": {"messages": [{"text": 123, "person_id": "Person_A"}]},
            "non-string person ID": {"messages": [{"text": "Text", "person_id": 123}]},
        }
        settings = LLMSettings()
        for name, invalid_thread in invalid_threads.items():
            with self.subTest(name=name):
                with (
                    mock.patch(
                        "message_disentaglement.api.CredentialResolver"
                    ) as resolver,
                    mock.patch(
                        "message_disentaglement.api.OpenAICompatibleClient"
                    ) as client_type,
                ):
                    with self.assertRaisesRegex(ValueError, "Thread 1"):
                        message_disentaglement.disentangle_threads(
                            [make_thread(), invalid_thread], settings
                        )
                resolver.assert_not_called()
                client_type.assert_not_called()

    def test_loaded_settings_and_resolver_key_with_thread_iterable(self) -> None:
        values = deepcopy(load_configuration())
        values["llm"]["base_url"] = "https://loaded.invalid/v1"
        values["llm"]["model"] = "loaded-model"
        values["llm"]["system_prompt_template"] = "Loaded prompt for $speakers"
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "library.yaml"
            path.write_text(yaml.safe_dump(values), encoding="utf-8")
            settings = LLMSettings.from_file(path)

        client = FakeChatClient([partition([("conversation_0", [0, 1])])])
        environment = {"LLM_API_KEY": "environment-test-key"}
        with (
            mock.patch("message_disentaglement.api.CredentialResolver") as resolver,
            mock.patch(
                "message_disentaglement.api.OpenAICompatibleClient",
                return_value=client,
            ) as client_type,
        ):
            resolver.return_value.resolve.return_value = "resolved-test-key"
            predictions = message_disentaglement.disentangle_threads(
                iter([make_thread()]), settings, environment=environment
            )

        self.assertEqual(settings.base_url, "https://loaded.invalid/v1")
        self.assertEqual(settings.model, "loaded-model")
        self.assertEqual(
            client.calls[0][0]["content"], "Loaded prompt for Person_A and Person_B"
        )
        resolver.assert_called_once_with(settings, environment)
        client_type.assert_called_once_with(
            settings, "resolved-test-key", environment=environment
        )
        self.assertEqual(len(predictions), 1)


if __name__ == "__main__":
    unittest.main()
