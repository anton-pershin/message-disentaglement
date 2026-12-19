"""External-LLM disentanglement components."""

import json
import os
import shlex
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import httpx

from message_disentaglement.baseline import Prediction, Thread, build_prediction


class ExternalAPIError(RuntimeError):
    """Report an external inference failure without exposing credentials."""


class PartitionError(ValueError):
    """Report an invalid conversation partition returned by the model."""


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


@dataclass(frozen=True)
class LLMSettings:  # pylint: disable=too-many-instance-attributes
    """Hold and validate external-LLM configuration."""

    base_url: str = "https://caila.io/api/openai/v1"
    model: str = "gpt-6-luna"
    reasoning_effort: str = "low"
    temperature: float = 0.0
    max_completion_tokens: int = 8000
    max_concurrent_requests: int = 32
    request_timeout_seconds: float = 120.0
    max_http_attempts: int = 3
    max_correction_attempts: int = 3
    api_key_env: str = "CAILA_API_KEY"
    api_key_file: str = "~/.config/env/common.sh"
    min_conversations: int = 2
    max_conversations: int = 3
    min_messages_per_conversation: int = 10

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_overrides(cls, overrides: Mapping[str, str]) -> "LLMSettings":
        """Build settings from supported ``llm.*`` command-line overrides."""
        defaults = cls()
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
        names = {item.name for item in fields(LLMSettings)}
        unknown = sorted(
            key for key in overrides if key.startswith("llm.") and key[4:] not in names
        )
        if unknown:
            raise ValueError(f"Unknown LLM configuration key: {unknown[0]}")
        updates: dict[str, Any] = {}
        for name in names:
            key = f"llm.{name}"
            if key not in overrides:
                continue
            raw_value = overrides[key]
            parser = parsers.get(name)
            if parser is not None:
                updates[name] = parser(key, raw_value)
            else:
                if not raw_value:
                    raise ValueError(f"{key} must not be empty")
                updates[name] = raw_value
        values = {
            item.name: getattr(defaults, item.name) for item in fields(LLMSettings)
        }
        values.update(updates)
        return cls(**values)

    def validate(self) -> None:
        """Reject settings that could cause incomplete or unbounded execution."""
        for name in ("base_url", "model", "reasoning_effort", "api_key_env"):
            if not getattr(self, name).strip():
                raise ValueError(f"llm.{name} must not be empty")
        if not self.api_key_file.strip():
            raise ValueError("llm.api_key_file must not be empty")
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
        if self.max_completion_tokens < 1:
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
        environment_value = self._environment.get(name)
        if environment_value and environment_value.strip():
            return environment_value.strip()
        try:
            path = Path(self._settings.api_key_file).expanduser()
            contents = path.read_text(encoding="utf-8")
        except (OSError, RuntimeError) as error:
            raise ValueError(
                f"API key {name!r} is unavailable and its file cannot be read: "
                f"{self._settings.api_key_file}"
            ) from error
        value: str | None = None
        for line in contents.splitlines():
            parsed = self._parse_assignment(line, name)
            if parsed is not None:
                value = parsed
        if value:
            return value
        raise ValueError(
            f"API key {name!r} is missing from the environment and "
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
        self._settings = settings
        self._api_key = api_key
        self._environment = os.environ if environment is None else environment
        self._post = httpx.post if http_post is None else http_post
        self._sleep = time.sleep if sleep is None else sleep

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return model content with bounded handling for transient HTTP errors."""
        if self._environment.get("VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE") == "1":
            raise ExternalAPIError("External inference API is unavailable")
        base_url = (
            self._environment.get("OPENAI_BASE_URL") or self._settings.base_url
        ).rstrip("/")
        payload = {
            "model": self._settings.model,
            "temperature": self._settings.temperature,
            "reasoning_effort": self._settings.reasoning_effort,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "max_completion_tokens": self._settings.max_completion_tokens,
        }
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


class LLMTransformer:
    """Transform label-free threads into predictions with an external LLM."""

    def __init__(self, client: ChatClient, settings: LLMSettings) -> None:
        self._client = client
        self._settings = settings

    def transform_many(self, threads: list[Thread]) -> list[Prediction]:
        """Transform threads concurrently while retaining their input order."""
        if not threads:
            return []
        executor = ThreadPoolExecutor(
            max_workers=self._settings.max_concurrent_requests
        )
        try:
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

    def transform(self, thread: Thread) -> Prediction:
        """Return one complete prediction with bounded correction attempts."""
        messages = thread["messages"]
        prompt = self._system_prompt(messages)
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
                feedback = self._correction_feedback(content, len(messages))
                conversation.extend(
                    [
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": feedback},
                    ]
                )
                content = self._client.complete(list(conversation))
            try:
                labels = parse_partition(content, len(messages))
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

    def _system_prompt(self, messages: list[dict[str, Any]]) -> str:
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
        return (
            "You recover the source conversations in an interleaved message thread.\n"
            f"The input contains {conversation_range} independent two-person "
            "conversations. Each source conversation contains at least "
            f"{self._settings.min_messages_per_conversation} messages. Within each "
            f"source conversation, speakers alternate between {speakers}, and source "
            "message order is preserved in the interleaved sequence.\n"
            "Assign every input message to exactly one source conversation. Use "
            "semantic continuity, question-answer relations, topic, references, and "
            "speaker-turn constraints. Infer the number of conversations.\n"
            'Return only a JSON object with this shape: {"conversations":['
            '{"conversation_id":"conversation_0","message_indices":[0,2]}]}.\n'
            "Use zero-based input indices. Each conversation_id must be unique. "
            "Every input index must occur exactly once across all conversations. "
            "List indices in ascending order. Do not include message text or "
            "explanations in the response."
        )

    @staticmethod
    def _correction_feedback(content: str, message_count: int) -> str:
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
        return (
            "The previous response was invalid. "
            f"Missing zero-based indices: {missing}. "
            f"Duplicate indices: {duplicates}. "
            "Reconsider the complete thread and return a corrected complete JSON "
            "partition. Check that every index from 0 through "
            f"{message_count - 1} occurs exactly once."
        )


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PartitionError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_partition(content: str, message_count: int) -> list[str]:
    """Parse a model partition and require exactly one label per input message."""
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
    return [label for label in labels if label is not None]
