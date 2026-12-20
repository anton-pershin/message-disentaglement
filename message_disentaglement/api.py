"""Public in-memory API for message disentanglement."""

from typing import Iterable, Literal, Mapping, overload

from message_disentaglement.baseline import Prediction, Thread, validate_thread
from message_disentaglement.llm import (
    CredentialResolver,
    LLMSettings,
    LLMTransformer,
    OpenAICompatibleClient,
    ThreadResult,
)


@overload
def disentangle_threads(
    threads: Iterable[Thread],
    settings: LLMSettings | None = None,
    *,
    api_key: str | None = None,
    environment: Mapping[str, str] | None = None,
    fail_soft: Literal[False] = False,
) -> list[Prediction]: ...


@overload
def disentangle_threads(
    threads: Iterable[Thread],
    settings: LLMSettings | None = None,
    *,
    api_key: str | None = None,
    environment: Mapping[str, str] | None = None,
    fail_soft: Literal[True],
) -> list[ThreadResult]: ...


@overload
def disentangle_threads(
    threads: Iterable[Thread],
    settings: LLMSettings | None = None,
    *,
    api_key: str | None = None,
    environment: Mapping[str, str] | None = None,
    fail_soft: bool,
) -> list[Prediction] | list[ThreadResult]: ...


def disentangle_threads(
    threads: Iterable[Thread],
    settings: LLMSettings | None = None,
    *,
    api_key: str | None = None,
    environment: Mapping[str, str] | None = None,
    fail_soft: bool = False,
) -> list[Prediction] | list[ThreadResult]:
    """Disentangle label-free threads, optionally isolating expected failures."""
    thread_list = [
        validate_thread(thread, f"Thread {index}")
        for index, thread in enumerate(threads)
    ]
    resolved_settings = LLMSettings() if settings is None else settings
    resolved_api_key = api_key
    if resolved_api_key is None:
        resolved_api_key = CredentialResolver(resolved_settings, environment).resolve()
    client = OpenAICompatibleClient(
        resolved_settings, resolved_api_key, environment=environment
    )
    transformer = LLMTransformer(client, resolved_settings)
    if fail_soft:
        return transformer.transform_many(thread_list, fail_soft=True)
    return transformer.transform_many(thread_list)
