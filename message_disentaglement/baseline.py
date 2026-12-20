"""Streaming baseline pipeline components."""

import json
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

Thread = dict[str, Any]
Prediction = dict[str, list[dict[str, str]]]


def _validate_hints(thread: Thread, location: str, message_count: int) -> None:
    """Validate optional grouping constraints after message validation."""
    if "hints" not in thread:
        return
    hints = thread["hints"]
    if not isinstance(hints, list):
        raise ValueError(f"{location}: hints must be a list")
    for group_number, group in enumerate(hints, start=1):
        if not isinstance(group, list) or not group:
            raise ValueError(
                f"{location}: hints group {group_number} must be a non-empty list"
            )
        for index in group:
            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError(
                    f"{location}: hints group {group_number} indices must be integers"
                )
            if not 0 <= index < message_count:
                raise ValueError(
                    f"{location}: hints group {group_number} index {index} "
                    f"is outside the range 0 through {message_count - 1}"
                )


def validate_thread(thread: Any, location: str) -> Thread:
    """Validate one label-free thread and include its source in any error."""
    if not isinstance(thread, dict):
        raise ValueError(f"{location}: thread must be a JSON object")
    messages = thread.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{location}: messages must be a non-empty list")
    for message_number, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            raise ValueError(
                f"{location}: message {message_number} must be a JSON object"
            )
        for field in ("text", "person_id"):
            if not isinstance(message.get(field), str):
                raise ValueError(
                    f"{location}: message {message_number} field {field!r} "
                    "must be a string"
                )
    _validate_hints(thread, location, len(messages))
    return thread


def load_threads(input_jsonl: str | Path) -> Iterator[Thread]:
    """Yield validated threads from a UTF-8 JSONL file."""
    input_path = Path(input_jsonl)
    try:
        with input_path.open(encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                try:
                    thread = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{input_path}: line {line_number}: "
                        f"malformed JSON: {error.msg}"
                    ) from error
                yield validate_thread(thread, f"{input_path}: line {line_number}")
    except OSError as error:
        raise ValueError(
            f"Unable to read input {input_path}: {error.strerror or error}"
        ) from error


def build_prediction(thread: Thread, conversation_ids: list[str]) -> Prediction:
    """Build a prediction from one conversation label per input message."""
    if len(conversation_ids) != len(thread["messages"]):
        raise ValueError("Conversation label count must match the message count")
    return {
        "messages": [
            {
                "text": message["text"],
                "person_id": message["person_id"],
                "predicted_conversation_id": conversation_id,
            }
            for message, conversation_id in zip(
                thread["messages"], conversation_ids, strict=True
            )
        ]
    }


def assign_conversation(thread: Thread) -> Prediction:
    """Assign every thread message to the baseline conversation."""
    return build_prediction(thread, ["conversation_0"] * len(thread["messages"]))


def write_predictions(
    predictions: Iterable[Prediction], output_json: str | Path
) -> Path:
    """Write predictions as UTF-8 JSONL and return the output path."""
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file as output_file:
            for prediction in predictions:
                output_file.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return output_path
