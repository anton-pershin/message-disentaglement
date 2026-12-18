"""Command-line orchestration for the baseline solution."""

import sys
from collections.abc import Sequence

from message_disentaglement.baseline import (
    assign_conversation,
    load_threads,
    write_predictions,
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


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve arguments and run the baseline pipeline."""
    arguments = sys.argv[1:] if argv is None else argv
    try:
        config = parse_arguments(arguments)
        predictions = (
            assign_conversation(thread)
            for thread in load_threads(config["input_jsonl"])
        )
        output_path = write_predictions(predictions, config["output_json"])
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
