"""External-LLM disentanglement components."""

import json
import os
import shlex
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from string import Template
from typing import Any, Callable, Literal, Mapping, Protocol, overload

import httpx

from message_disentaglement.baseline import Prediction, Thread, build_prediction
from message_disentaglement.configuration import load_configuration


class ExternalAPIError(RuntimeError):
    """Report an external inference failure without exposing credentials."""


class PartitionError(ValueError):
    """Report an invalid conversation partition returned by the model."""


@dataclass(frozen=True)
class ThreadResult:
    """Contain one ordered prediction or expected per-thread execution error."""

    thread_index: int
    prediction: Prediction | None = None
    error: ExternalAPIError | PartitionError | None = None

    def __post_init__(self) -> None:
        """Require exactly one outcome so failures cannot look like successes."""
        if (self.prediction is None) == (self.error is None):
            raise ValueError("ThreadResult requires exactly one prediction or error")


class ChatClient(Protocol):  # pylint: disable=too-few-public-methods
    """Define the transport interface required by the transformer."""

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return text content for a chat-completions request."""


def _parse_integer(name: str, value: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {value!r}") from error


def _parse_float(name: str, value: str) -> float:
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be numeric, got {value!r}") from error


def _validate_template(name: str, template: str, allowed: set[str]) -> None:
    """Reject invalid syntax and unsupported placeholders on Python 3.10+."""
    parsed = Template(template)
    for match in parsed.pattern.finditer(template):
        if match.group("invalid") is not None:
            raise ValueError(
                f"Invalid placeholder syntax in llm.{name}: {match.group(0)!r}"
            )
        placeholder = match.group("named") or match.group("braced")
        if placeholder is not None and placeholder not in allowed:
            raise ValueError(
                f"llm.{name} contains unsupported placeholder {placeholder!r}"
            )


_RESERVED_REQUEST_FIELDS = frozenset(
    {
        "model",
        "temperature",
        "reasoning_effort",
        "messages",
        "response_format",
        "max_completion_tokens",
    }
)


class _UnsetValue:  # pylint: disable=too-few-public-methods
    """Distinguish omitted constructor arguments from explicit null values."""


_UNSET = _UnsetValue()


def _is_json_value(value: Any) -> bool:
    """Return whether a value has a finite, string-keyed JSON representation."""
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return isfinite(value)
    if isinstance(value, Mapping):
        return all(
            isinstance(key, str) and bool(key.strip()) and _is_json_value(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return all(_is_json_value(item) for item in value)
    return False


def _validate_extra_body_parameters(value: Any) -> None:
    """Reject unsafe or ambiguous provider-specific request parameters."""
    if not isinstance(value, Mapping):
        raise ValueError("llm.extra_body_parameters must be a mapping")
    for key in value:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                "llm.extra_body_parameters must have non-empty string keys"
            )
        if key in _RESERVED_REQUEST_FIELDS:
            raise ValueError(
                "llm.extra_body_parameters must not override reserved request "
                f"field {key!r}"
            )
    try:
        valid = _is_json_value(value)
    except RecursionError:
        valid = False
    if not valid:
        raise ValueError(
            "llm.extra_body_parameters must contain only finite JSON values "
            "with non-empty string keys"
        )


def _copy_json_value(value: Any) -> Any:
    """Copy validated JSON data into built-in containers."""
    if isinstance(value, Mapping):
        return {key: _copy_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy_json_value(item) for item in value]
    return value


@dataclass(frozen=True, init=False)
class LLMSettings:  # pylint: disable=too-many-instance-attributes,too-many-arguments
    """Hold and validate external-LLM configuration from the shared YAML file."""

    base_url: str
    model: str
    reasoning_effort: str | None
    temperature: float
    max_completion_tokens: int | None
    max_concurrent_requests: int
    request_timeout_seconds: float
    max_http_attempts: int
    max_correction_attempts: int
    api_key_env: str
    api_key_file: str
    min_conversations: int
    max_conversations: int
    min_messages_per_conversation: int
    system_prompt_template: str
    correction_feedback_template: str
    extra_body_parameters: dict[str, Any]

    # pylint: disable=unused-argument
    # pylint: disable-next=too-many-locals,too-many-positional-arguments
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None | _UnsetValue = _UNSET,
        temperature: float | None = None,
        max_completion_tokens: int | str | None | _UnsetValue = _UNSET,
        max_concurrent_requests: int | None = None,
        request_timeout_seconds: float | None = None,
        max_http_attempts: int | None = None,
        max_correction_attempts: int | None = None,
        api_key_env: str | None = None,
        api_key_file: str | None = None,
        min_conversations: int | None = None,
        max_conversations: int | None = None,
        min_messages_per_conversation: int | None = None,
        system_prompt_template: str | None = None,
        correction_feedback_template: str | None = None,
        extra_body_parameters: Mapping[str, Any] | _UnsetValue = _UNSET,
    ) -> None:
        arguments = locals()
        provided = {item.name: arguments[item.name] for item in fields(self)}
        defaults = self._default_values()
        names = {item.name for item in fields(self)}
        unknown = sorted(set(defaults) - names)
        if unknown:
            raise ValueError(f"Unknown LLM configuration key: llm.{unknown[0]}")
        missing = sorted(names - set(defaults))
        if missing:
            raise ValueError(f"Missing LLM configuration key: llm.{missing[0]}")
        explicit_null_fields = {
            "reasoning_effort",
            "max_completion_tokens",
            "extra_body_parameters",
        }
        for item in fields(self):
            value = provided[item.name]
            if value is _UNSET or (
                value is None and item.name not in explicit_null_fields
            ):
                value = defaults[item.name]
            if (
                item.name in {"reasoning_effort", "max_completion_tokens"}
                and isinstance(value, str)
                and not value.strip()
            ):
                value = None
            object.__setattr__(self, item.name, value)
        self.validate()
        object.__setattr__(
            self,
            "extra_body_parameters",
            _copy_json_value(self.extra_body_parameters),
        )

    # pylint: enable=unused-argument
    @staticmethod
    def _default_values() -> dict[str, Any]:
        configuration = load_configuration()
        values = configuration.get("llm")
        if not isinstance(values, dict):
            raise ValueError("Configuration key 'llm' must be a mapping")
        return values

    @classmethod
    def from_config(cls, configuration: Mapping[str, Any]) -> "LLMSettings":
        """Build settings from a loaded root configuration mapping."""
        values = configuration.get("llm")
        if not isinstance(values, Mapping):
            raise ValueError("Configuration key 'llm' must be a mapping")
        return cls.from_mapping(values)

    @classmethod
    def from_file(cls, config_path: str | Path) -> "LLMSettings":
        """Build settings from a YAML file without changing global state."""
        return cls.from_config(load_configuration(config_path=config_path))

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, str]) -> "LLMSettings":
        """Build settings from supported Hydra-style command-line overrides."""
        configuration = load_configuration(overrides)
        return cls.from_config(configuration)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LLMSettings":
        """Build settings from selected values over the YAML defaults."""
        parsers: dict[str, Callable[[str, str], Any]] = {
            "temperature": _parse_float,
            "max_completion_tokens": _parse_integer,
            "max_concurrent_requests": _parse_integer,
            "request_timeout_seconds": _parse_float,
            "max_http_attempts": _parse_integer,
            "max_correction_attempts": _parse_integer,
            "min_conversations": _parse_integer,
            "max_conversations": _parse_integer,
            "min_messages_per_conversation": _parse_integer,
        }
        names = {item.name for item in fields(cls)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"Unknown LLM configuration key: llm.{unknown[0]}")
        updates: dict[str, Any] = {}
        optional_fields = {"reasoning_effort", "max_completion_tokens"}
        for name, raw_value in values.items():
            key = f"llm.{name}"
            if raw_value is None:
                if name in optional_fields:
                    updates[name] = None
                    continue
                raise ValueError(f"{key} must not be null")
            if (
                name in optional_fields
                and isinstance(raw_value, str)
                and not raw_value.strip()
            ):
                updates[name] = None
                continue
            parser = parsers.get(name)
            if parser is not None and isinstance(raw_value, str):
                updates[name] = parser(key, raw_value)
            else:
                updates[name] = raw_value
        return cls(**updates)

    # pylint: disable-next=too-many-branches
    def validate(self) -> None:
        """Reject settings that could cause incomplete or unbounded execution."""
        string_fields = (
            "base_url",
            "model",
            "api_key_env",
            "api_key_file",
            "system_prompt_template",
            "correction_feedback_template",
        )
        for name in string_fields:
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"llm.{name} must be a non-empty string")
        if self.reasoning_effort is not None and (
            not isinstance(self.reasoning_effort, str)
            or not self.reasoning_effort.strip()
        ):
            raise ValueError("llm.reasoning_effort must be null or a non-empty string")
        integer_fields = (
            "max_concurrent_requests",
            "max_http_attempts",
            "max_correction_attempts",
            "min_conversations",
            "max_conversations",
            "min_messages_per_conversation",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"llm.{name} must be an integer")
        if self.max_completion_tokens is not None and (
            not isinstance(self.max_completion_tokens, int)
            or isinstance(self.max_completion_tokens, bool)
        ):
            raise ValueError(
                "llm.max_completion_tokens must be null, empty, or an integer"
            )
        _validate_extra_body_parameters(self.extra_body_parameters)
        for name in ("temperature", "request_timeout_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"llm.{name} must be numeric")
            if not isfinite(value):
                raise ValueError(f"llm.{name} must be finite")
        _validate_template(
            "system_prompt_template",
            self.system_prompt_template,
            {
                "conversation_range",
                "min_messages_per_conversation",
                "speakers",
                "grouping_hints",
            },
        )
        _validate_template(
            "correction_feedback_template",
            self.correction_feedback_template,
            {
                "missing_indices",
                "duplicate_indices",
                "last_message_index",
                "split_hints",
            },
        )
        if self.max_concurrent_requests < 1:
            raise ValueError("llm.max_concurrent_requests must be at least 1")
        if not 1 <= self.max_http_attempts <= 3:
            raise ValueError("llm.max_http_attempts must be between 1 and 3")
        if not 0 <= self.max_correction_attempts <= 3:
            raise ValueError("llm.max_correction_attempts must be between 0 and 3")
        if not 0 < self.request_timeout_seconds <= 600:
            raise ValueError(
                "llm.request_timeout_seconds must be greater than 0 and at most 600"
            )
        if self.max_completion_tokens is not None and self.max_completion_tokens < 1:
            raise ValueError("llm.max_completion_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("llm.temperature must not be negative")
        if self.min_conversations < 1:
            raise ValueError("llm.min_conversations must be at least 1")
        if self.max_conversations < self.min_conversations:
            raise ValueError(
                "llm.max_conversations must be at least llm.min_conversations"
            )
        if self.min_messages_per_conversation < 1:
            raise ValueError("llm.min_messages_per_conversation must be at least 1")


class CredentialResolver:  # pylint: disable=too-few-public-methods
    """Resolve one API key from an environment variable or assignment file."""

    def __init__(
        self, settings: LLMSettings, environment: Mapping[str, str] | None = None
    ) -> None:
        self._settings = settings
        self._environment = os.environ if environment is None else environment

    def resolve(self) -> str:
        """Return a non-empty key without logging or executing the source file."""
        name = self._settings.api_key_env
        names = [name]
        if name == "LLM_API_KEY":
            names.append("CAILA_API_KEY")
        names_description = ", ".join(repr(candidate) for candidate in names)
        contents: str | None = None
        read_error: OSError | RuntimeError | UnicodeError | None = None
        for candidate in names:
            environment_value = self._environment.get(candidate)
            if environment_value and environment_value.strip():
                return environment_value.strip()
            if contents is None and read_error is None:
                try:
                    path = Path(self._settings.api_key_file).expanduser()
                    contents = path.read_text(encoding="utf-8")
                except (OSError, RuntimeError, UnicodeError) as error:
                    read_error = error
            if contents is None:
                continue
            value: str | None = None
            for line in contents.splitlines():
                parsed = self._parse_assignment(line, candidate)
                if parsed is not None:
                    value = parsed
            if value:
                return value
        if read_error is not None:
            raise ValueError(
                f"API keys {names_description} are unavailable and the credential "
                f"file cannot be read: {self._settings.api_key_file}"
            ) from read_error
        raise ValueError(
            f"API keys {names_description} are missing from the environment and "
            f"{self._settings.api_key_file}"
        )

    @staticmethod
    def _parse_assignment(line: str, name: str) -> str | None:
        statement = line.strip()
        if statement.startswith("export "):
            statement = statement[7:].lstrip()
        prefix = f"{name}="
        if not statement.startswith(prefix):
            return None
        raw_value = statement[len(prefix) :].strip()
        try:
            values = shlex.split(raw_value, comments=True, posix=True)
        except ValueError as error:
            raise ValueError(f"Invalid API key assignment for {name}") from error
        if len(values) != 1 or not values[0]:
            raise ValueError(f"Invalid API key assignment for {name}")
        return values[0]


class OpenAICompatibleClient:  # pylint: disable=too-few-public-methods
    """Call one OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        settings: LLMSettings,
        api_key: str,
        environment: Mapping[str, str] | None = None,
        http_post: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("API key must not be empty")
        settings.validate()
        self._settings = deepcopy(settings)
        self._api_key = api_key
        self._environment = os.environ if environment is None else environment
        self._post = httpx.post if http_post is None else http_post
        self._sleep = time.sleep if sleep is None else sleep

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return model content with bounded handling for transient HTTP errors."""
        if self._environment.get("VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE") == "1":
            raise ExternalAPIError("External inference API is unavailable")
        base_url = self._settings.base_url.strip()
        for name in ("LLM_BASE_URL", "OPENAI_BASE_URL"):
            environment_value = self._environment.get(name)
            if environment_value and environment_value.strip():
                base_url = environment_value.strip()
                break
        base_url = base_url.rstrip("/")
        payload: dict[str, Any] = {
            "model": self._settings.model,
            "temperature": self._settings.temperature,
        }
        if self._settings.reasoning_effort is not None:
            payload["reasoning_effort"] = self._settings.reasoning_effort
        payload["messages"] = messages
        payload["response_format"] = {"type": "json_object"}
        if self._settings.max_completion_tokens is not None:
            payload["max_completion_tokens"] = self._settings.max_completion_tokens
        payload.update(_copy_json_value(self._settings.extra_body_parameters))
        headers = {"Authorization": f"Bearer {self._api_key}"}
        url = f"{base_url}/chat/completions"
        attempts = self._settings.max_http_attempts
        for attempt in range(attempts):
            try:
                response = self._post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._settings.request_timeout_seconds,
                )
            except httpx.RequestError as error:
                if attempt + 1 >= attempts:
                    raise ExternalAPIError(
                        "External inference API request failed after "
                        f"{attempts} attempts (network error)"
                    ) from error
                self._sleep(min(2.0**attempt, 5.0))
                continue
            if response.status_code == 200:
                return self._response_content(response)
            retryable = response.status_code == 429 or response.status_code >= 500
            if not retryable or attempt + 1 >= attempts:
                raise ExternalAPIError(
                    "External inference API request failed with HTTP status "
                    f"{response.status_code}"
                )
            self._sleep(min(2.0**attempt, 5.0))
        raise ExternalAPIError("External inference API request failed")

    @staticmethod
    def _response_content(response: Any) -> str:
        try:
            payload = response.json()
            choices = payload["choices"]
            content = choices[0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ExternalAPIError(
                "External inference API returned an invalid response envelope"
            ) from error
        if not isinstance(content, str) or not content:
            raise ExternalAPIError(
                "External inference API returned an invalid response envelope"
            )
        return content


def _grouping_hints_prompt(hints: list[list[int]]) -> str:
    """Render an optional system-prompt fragment without changing empty input."""
    if not hints:
        return ""
    return (
        "\nGrouping hints are constraints, not conversation IDs: "
        f"{json.dumps(hints)}. Every message index within each inner list must be "
        "assigned to the same conversation. Different hint groups may share a "
        "conversation, and unhinted messages may join any conversation."
    )


def _split_hints_prompt(
    split_hints: list[list[int]], messages: list[dict[str, Any]]
) -> str:
    """Render correction feedback only when a complete response splits hints."""
    if not split_hints:
        return ""
    quoted_groups: list[dict[str, Any]] = []
    for group in split_hints:
        seen: set[int] = set()
        quoted_messages: list[dict[str, Any]] = []
        for index in group:
            if index in seen:
                continue
            seen.add(index)
            message = messages[index]
            text = message["text"]
            if len(text) > 200:
                text = text[:197] + "..."
            quoted_messages.append(
                {
                    "index": index,
                    "person_id": message["person_id"],
                    "text": text,
                }
            )
        quoted_groups.append({"indices": group, "messages": quoted_messages})
    quoted = json.dumps(quoted_groups, ensure_ascii=False)
    return (
        f" Split grouping hints: {json.dumps(split_hints)}. "
        f"Split grouping hint messages: {quoted}. All indices in each split hint "
        "must stay in the same conversation."
    )


class LLMTransformer:
    """Transform label-free threads into predictions with an external LLM."""

    def __init__(self, client: ChatClient, settings: LLMSettings) -> None:
        self._client = client
        self._settings = settings

    @overload
    def transform_many(
        self, threads: list[Thread], *, fail_soft: Literal[False] = False
    ) -> list[Prediction]: ...

    @overload
    def transform_many(
        self, threads: list[Thread], *, fail_soft: Literal[True]
    ) -> list[ThreadResult]: ...

    def transform_many(
        self, threads: list[Thread], *, fail_soft: bool = False
    ) -> list[Prediction] | list[ThreadResult]:
        """Transform threads concurrently while retaining their input order."""
        if not threads:
            return []
        executor = ThreadPoolExecutor(
            max_workers=self._settings.max_concurrent_requests
        )
        try:
            if fail_soft:
                return list(executor.map(self._transform_result, enumerate(threads)))
            return list(executor.map(self._transform_indexed, enumerate(threads)))
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    def _transform_indexed(self, indexed_thread: tuple[int, Thread]) -> Prediction:
        """Add the stable input position to expected transformation errors."""
        index, thread = indexed_thread
        try:
            return self.transform(thread)
        except ExternalAPIError as error:
            raise ExternalAPIError(f"Thread {index}: {error}") from error
        except PartitionError as error:
            raise PartitionError(f"Thread {index}: {error}") from error

    def _transform_result(self, indexed_thread: tuple[int, Thread]) -> ThreadResult:
        """Capture only expected per-thread failures in an ordered result."""
        index, _ = indexed_thread
        try:
            prediction = self._transform_indexed(indexed_thread)
        except (ExternalAPIError, PartitionError) as error:
            return ThreadResult(thread_index=index, error=error)
        return ThreadResult(thread_index=index, prediction=prediction)

    def transform(self, thread: Thread) -> Prediction:
        """Return one complete prediction with bounded correction attempts."""
        messages = thread["messages"]
        hints = thread.get("hints", [])
        prompt = self._system_prompt(messages, hints)
        serialized = json.dumps(
            {
                "messages": [
                    {
                        "index": index,
                        "person_id": message["person_id"],
                        "text": message["text"],
                    }
                    for index, message in enumerate(messages)
                ]
            },
            ensure_ascii=False,
        )
        conversation = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": serialized},
        ]
        content = self._client.complete(list(conversation))
        last_error: PartitionError | None = None
        for correction_attempt in range(self._settings.max_correction_attempts + 1):
            if correction_attempt:
                feedback = self._correction_feedback(content, messages, hints)
                conversation.extend(
                    [
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": feedback},
                    ]
                )
                content = self._client.complete(list(conversation))
            try:
                labels = parse_partition(content, len(messages), hints)
            except PartitionError as error:
                last_error = error
            else:
                return build_prediction(thread, labels)
        attempt_limit = self._settings.max_correction_attempts
        attempt_noun = "attempt" if attempt_limit == 1 else "attempts"
        raise PartitionError(
            f"Invalid LLM partition after {attempt_limit} correction {attempt_noun}: "
            f"{last_error}"
        ) from last_error

    @staticmethod
    def _render_template(
        name: str, template: str, substitutions: Mapping[str, object]
    ) -> str:
        try:
            return Template(template).substitute(substitutions)
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"llm.{name} contains an unknown or invalid placeholder"
            ) from error

    def _system_prompt(
        self, messages: list[dict[str, Any]], hints: list[list[int]]
    ) -> str:
        minimum = self._settings.min_conversations
        maximum = self._settings.max_conversations
        if (minimum, maximum) == (2, 3):
            conversation_range = "two or three"
        elif minimum == maximum:
            conversation_range = f"exactly {minimum}"
        else:
            conversation_range = f"between {minimum} and {maximum}"
        person_ids = sorted({message["person_id"] for message in messages})
        if len(person_ids) == 2:
            speakers = f"{person_ids[0]} and {person_ids[1]}"
        else:
            speakers = "the person_id values in each source conversation"
        return self._render_template(
            "system_prompt_template",
            self._settings.system_prompt_template,
            {
                "conversation_range": conversation_range,
                "min_messages_per_conversation": (
                    self._settings.min_messages_per_conversation
                ),
                "speakers": speakers,
                "grouping_hints": _grouping_hints_prompt(hints),
            },
        )

    def _correction_feedback(
        self,
        content: str,
        messages: list[dict[str, Any]],
        hints: list[list[int]],
    ) -> str:
        message_count = len(messages)
        indices: list[int] = []
        try:
            payload = json.loads(content)
            conversations = payload["conversations"]
            for conversation in conversations:
                for index in conversation["message_indices"]:
                    if isinstance(index, int) and not isinstance(index, bool):
                        indices.append(index)
        except (KeyError, TypeError, ValueError):
            indices = []
        missing = sorted(set(range(message_count)) - set(indices))
        duplicates = sorted(
            index for index, count in Counter(indices).items() if count > 1
        )
        split_hints = _response_split_hints(content, message_count, hints)
        return self._render_template(
            "correction_feedback_template",
            self._settings.correction_feedback_template,
            {
                "missing_indices": missing,
                "duplicate_indices": duplicates,
                "last_message_index": message_count - 1,
                "split_hints": _split_hints_prompt(split_hints, messages),
            },
        )


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PartitionError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _split_hint_groups(labels: list[str], hints: list[list[int]]) -> list[list[int]]:
    """Return each hint whose input indices have different conversation labels."""
    return [group for group in hints if len({labels[index] for index in group}) > 1]


def parse_partition(
    content: str, message_count: int, hints: list[list[int]] | None = None
) -> list[str]:
    """Parse a complete model partition and enforce optional grouping hints."""
    try:
        payload = json.loads(content, object_pairs_hook=_unique_json_object)
    except json.JSONDecodeError as error:
        raise PartitionError(f"Malformed partition JSON: {error.msg}") from error
    if not isinstance(payload, dict) or set(payload) != {"conversations"}:
        raise PartitionError("Partition must contain only a conversations list")
    conversations = payload["conversations"]
    if not isinstance(conversations, list) or not conversations:
        raise PartitionError("Partition conversations must be a non-empty list")
    labels: list[str | None] = [None] * message_count
    conversation_ids: set[str] = set()
    for conversation in conversations:
        if not isinstance(conversation, dict) or set(conversation) != {
            "conversation_id",
            "message_indices",
        }:
            raise PartitionError("Each conversation has an invalid schema")
        conversation_id = conversation["conversation_id"]
        if (
            not isinstance(conversation_id, str)
            or not conversation_id.strip()
            or conversation_id in conversation_ids
        ):
            raise PartitionError("Conversation IDs must be unique non-empty strings")
        conversation_ids.add(conversation_id)
        indices = conversation["message_indices"]
        if not isinstance(indices, list) or not indices:
            raise PartitionError("Conversation message_indices must be non-empty lists")
        for index in indices:
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < message_count
            ):
                raise PartitionError(f"Invalid message index: {index!r}")
            if labels[index] is not None:
                raise PartitionError(f"Duplicate message index: {index}")
            labels[index] = conversation_id
    missing = [index for index, label in enumerate(labels) if label is None]
    if missing:
        raise PartitionError(f"Missing message indices: {missing}")
    parsed_labels = [label for label in labels if label is not None]
    split_hints = _split_hint_groups(parsed_labels, hints or [])
    if split_hints:
        raise PartitionError(f"Split grouping hints: {json.dumps(split_hints)}")
    return parsed_labels


def _response_split_hints(
    content: str, message_count: int, hints: list[list[int]]
) -> list[list[int]]:
    """Find split hints only in an otherwise structurally valid response."""
    if not hints:
        return []
    try:
        labels = parse_partition(content, message_count)
    except PartitionError:
        return []
    return _split_hint_groups(labels, hints)
