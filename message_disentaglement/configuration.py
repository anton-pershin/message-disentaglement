"""Load shared YAML configuration and apply Hydra-style overrides."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "config_disentangle.yaml"
)
_TYPED_OVERRIDE_PREFIX = "llm.extra_body_parameters"
_TYPED_OVERRIDE_KEYS = {
    "llm.reasoning_effort",
    "llm.max_completion_tokens",
    _TYPED_OVERRIDE_PREFIX,
}


def load_configuration(
    overrides: Mapping[str, str] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a fresh configuration with command-line values applied last."""
    path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(
            f"Unable to read configuration {path}: {error.strerror or error}"
        ) from error
    try:
        loaded = yaml.safe_load(contents)
    except yaml.YAMLError as error:
        raise ValueError(f"Unable to parse configuration {path}") from error
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration {path} must contain a mapping")
    configuration = deepcopy(loaded)
    for key, value in (overrides or {}).items():
        _apply_override(configuration, key, value)
    return configuration


def _apply_override(configuration: dict[str, Any], key: str, value: str) -> None:
    normalized = key[1:] if key.startswith("+") else key
    parts = normalized.split(".")
    if not normalized or any(not part for part in parts):
        raise ValueError(f"Invalid configuration override key: {key!r}")
    parsed_value: Any = value
    if normalized in _TYPED_OVERRIDE_KEYS or normalized.startswith(
        f"{_TYPED_OVERRIDE_PREFIX}."
    ):
        try:
            parsed_value = yaml.safe_load(value)
        except yaml.YAMLError as error:
            raise ValueError(
                f"Unable to parse configuration override {normalized}"
            ) from error
    target = configuration
    for part in parts[:-1]:
        child = target.get(part)
        if child is None:
            child = {}
            target[part] = child
        if not isinstance(child, dict):
            raise ValueError(
                f"Configuration key {part!r} must be a mapping for override {key!r}"
            )
        target = child
    target[parts[-1]] = parsed_value
