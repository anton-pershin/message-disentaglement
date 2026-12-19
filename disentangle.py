"""Command-line orchestration for message disentanglement."""

import sys
from collections.abc import Sequence
from pathlib import Path

from message_disentaglement.baseline import (
    assign_conversation,
    load_threads,
    write_predictions,
)
from message_disentaglement.llm import (
    CredentialResolver,
    ExternalAPIError,
    LLMSettings,
    LLMTransformer,
    OpenAICompatibleClient,
)


def parse_arguments(arguments: Sequence[str]) -> dict[str, str]:
    """Parse Hydra-style overrides and validate required paths."""
    config: dict[str, str] = {}
    for argument in arguments:
        key, separator, value = argument.partition("=")
        if not separator or not key:
            raise ValueError(
                f"Invalid argument {argument!r}; expected Hydra-style key=value"
            )
        config[key] = value
    for name in ("input_jsonl", "output_json"):
        if not config.get(name):
            raise ValueError(f"Missing or empty required argument: {name}")
    return config


def _run_llm(config: dict[str, str]) -> Path:
    """Validate all input, run the external transformer, and persist predictions."""
    settings = LLMSettings.from_overrides(config)
    threads = list(load_threads(config["input_jsonl"]))
    api_key = CredentialResolver(settings).resolve()
    client = OpenAICompatibleClient(settings, api_key)
    transformer = LLMTransformer(client, settings)
    predictions = transformer.transform_many(threads)
    return write_predictions(predictions, config["output_json"])


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve arguments and run the selected disentanglement pipeline."""
    arguments = sys.argv[1:] if argv is None else argv
    try:
        config = parse_arguments(arguments)
        method = config.get("method", "llm")
        if method == "llm":
            output_path = _run_llm(config)
        elif method == "baseline":
            predictions = (
                assign_conversation(thread)
                for thread in load_threads(config["input_jsonl"])
            )
            output_path = write_predictions(predictions, config["output_json"])
        else:
            raise ValueError(f"Unknown disentanglement method: {method!r}")
    except (OSError, ValueError, ExternalAPIError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
