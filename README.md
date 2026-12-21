# message-disentaglement

A pipeline for assigning interleaved messages to conversations. The default method sends each label-free thread to an external OpenAI-compatible LLM and validates the returned JSON partition. An explicit constant-conversation baseline remains available for diagnostics.

## Requirements and installation

Python 3.10 or later is required. Install the runtime dependencies before using either method:

```bash
python -m pip install -r requirements.txt
```

The baseline disentanglement logic has no external inference or network calls. The default method uses an external OpenAI-compatible API.

## LLM usage

```bash
python disentangle.py input_jsonl=path/to/threads.jsonl output_json=path/to/predictions.jsonl
```

The default configuration uses:

- Base URL `https://caila.io/api/openai/v1` and model `gpt-6-luna`.
- Low reasoning effort, temperature 0, and at most 8,000 completion tokens per request.
- At most 32 concurrent API requests. Each initial request handles one interleaved message thread.
- Prompt constraints of two or three conversations and at least 10 messages per source conversation.

Resolve the API key from `LLM_API_KEY`, then from its assignment in `~/.config/env/common.sh`. If neither source contains it, the resolver checks `CAILA_API_KEY` in the environment and then in that file for backward compatibility. The resolver does not execute the file. A custom `llm.api_key_env` uses only the configured name and does not use the legacy fallback. Keep credentials out of command-line arguments and shared configuration.

Configuration uses Hydra-style `key=value` overrides. For example:

```bash
python disentangle.py \
  input_jsonl=path/to/threads.jsonl \
  output_json=path/to/predictions.jsonl \
  llm.max_concurrent_requests=16 \
  llm.request_timeout_seconds=90 \
  llm.min_messages_per_conversation=1
```

The CLI loads `config/config_disentangle.yaml` before applying overrides. This file is the only source of LLM defaults, including the system and correction prompt templates. Ordinary `key=value` and `+key=value` overrides both take precedence. Unrelated Hydra overrides remain accepted for validator compatibility.

`LLM_BASE_URL` overrides `OPENAI_BASE_URL`, which overrides configured `llm.base_url`. The two environment variables are optional. When both are absent, the configured base URL is used.

### Provider-specific request bodies

Use `llm.extra_body_parameters` to add provider-specific fields to the top-level chat-completions JSON body. The default is an empty mapping, which leaves the request unchanged. Each value must be JSON-serializable; nested objects must have non-empty string keys, and numbers must be finite. The mapping itself is not sent as an `extra_body_parameters` field.

For a vLLM deployment that serves Qwen3 without thinking, use configuration such as:

```yaml
llm:
  base_url: https://vllm.example/v1
  model: Qwen3
  reasoning_effort: null
  max_completion_tokens: null
  extra_body_parameters:
    chat_template_kwargs:
      enable_thinking: false
    max_tokens: 8000
```

This sends `chat_template_kwargs` and `max_tokens` at the top level and omits `reasoning_effort` and `max_completion_tokens`. Remove `max_tokens` if the deployment does not need the legacy token-limit field. The client still requests `response_format: {"type": "json_object"}` and applies the same strict partition parser to the response.

`reasoning_effort` and `max_completion_tokens` are independently optional. Null, empty, or whitespace-only values normalize to null and remove the corresponding request key. When present, reasoning effort must be a non-empty string and maximum completion tokens must be a positive integer. An omitted Python constructor argument still inherits its YAML default; pass an explicit null or empty value to disable that field:

```python
from message_disentaglement import LLMSettings

settings = LLMSettings(
    base_url="https://vllm.example/v1",
    model="Qwen3",
    reasoning_effort=None,
    max_completion_tokens="",
    extra_body_parameters={
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 8000,
    },
)
```

The same settings work through CLI overrides. Extra-body override values use YAML syntax, so quote the complete shell argument and any string that YAML would otherwise convert:

```bash
python disentangle.py \
  input_jsonl=path/to/threads.jsonl \
  output_json=path/to/predictions.jsonl \
  llm.base_url=https://vllm.example/v1 \
  llm.model=Qwen3 \
  llm.reasoning_effort=null \
  llm.max_completion_tokens= \
  'llm.extra_body_parameters={chat_template_kwargs: {enable_thinking: false}, max_tokens: 8000}'
```

Nested overrides are also supported, for example `llm.extra_body_parameters.chat_template_kwargs.enable_thinking=false` and `+llm.extra_body_parameters.max_tokens=8000`. Their values are parsed as YAML scalars or collections. Other override keys retain their existing conversion behavior.

Extra parameters cannot replace the standard request fields `model`, `temperature`, `reasoning_effort`, `messages`, `response_format`, or `max_completion_tokens`. Configure optional standard fields through their own keys. Other fields, including `max_tokens`, are allowed. Invalid mappings, values, and reserved-field overlaps fail settings validation before inference, and errors do not include extra-body values. The client validates and deep-copies its settings when constructed. Later in-place changes to the caller's extra-body mapping do not change that client's requests.

The system template supports `$conversation_range`, `$min_messages_per_conversation`, `$speakers`, and `$grouping_hints`. The correction template supports `$missing_indices`, `$duplicate_indices`, `$last_message_index`, and `$split_hints`. The grouping placeholders expand to optional constraint fragments; they are empty when the corresponding hints are absent or intact. Use `$$` for a literal dollar sign. These are Python `string.Template` substitutions; wire-format keys and error messages remain in code. Settings validate template syntax and allowed placeholder names when constructed.

For a structurally valid response that splits grouping hints, `$split_hints` retains the split index lists and adds `Split grouping hint messages:` followed by a JSON array. Each array item contains the original `indices` list and a `messages` list. Each message object contains `index`, `person_id`, and `text`. Text longer than 200 characters is rendered as its first 197 characters followed by `...`; shorter text is unchanged. JSON encoding preserves Unicode and escapes quotes, backslashes, and line breaks. A repeated index remains in `indices` but occurs only once in that group's `messages`. A message shared by overlapping split groups occurs in each group so every group is self-contained. The initial `$grouping_hints` fragment remains index-only. Both placeholders retain their existing empty-value behavior, and custom templates need no new placeholders.

The model must return every zero-based input index exactly once. Up to three correction requests are allowed for invalid partitions; configure this bound with `llm.max_correction_attempts`. Invalid output, missing credentials, unavailable APIs, and exhausted HTTP retries cause a non-zero exit status and no complete prediction file.

## Library use

Load settings from YAML and disentangle in-memory label-free threads directly:

```python
from message_disentaglement import LLMSettings, disentangle_threads

settings = LLMSettings.from_file("config/config_disentangle.yaml")
threads = [
    {
        "messages": [
            {"text": "Hello", "person_id": "person_0"},
            {"text": "Hi", "person_id": "person_1"},
        ]
    }
]
predictions = disentangle_threads(threads, settings)
```

The function uses the configured credential resolver by default. Pass `api_key=<consumer-provided-key>` to supply credentials explicitly. By default, it returns predictions in input order and propagates the first failure through the existing fail-hard batch path. It does not invoke the CLI or spawn a subprocess. All threads are materialized and validated with the JSONL thread validator before credential resolution or external calls. Malformed in-memory input raises a descriptive `ValueError` without inference requests.

Consumers can also construct settings with selected values; omitted values come from the same YAML defaults:

```python
settings = LLMSettings(
    base_url="https://provider.example/v1",
    model="provider-model",
    system_prompt_template="Disentangle the thread for $speakers.",
    correction_feedback_template=(
        "Correct the partition. Missing indices: $missing_indices."
    ),
)
```

### Fail-soft batch results

Set the keyword-only `fail_soft=True` option to isolate expected failures for individual input threads:

```python
results = disentangle_threads(threads, settings, fail_soft=True)

for result in results:
    if result.error is None:
        consume_prediction(result.prediction)
    else:
        # Apply the caller's fallback to this input position only.
        consume_fallback(result.thread_index, cause=result.error)
```

`consume_prediction` and `consume_fallback` represent consumer operations. The call returns one immutable `ThreadResult` per input thread, in input order. Each result has a zero-based `thread_index` and exactly one non-null outcome: `prediction` on success or `error` on an expected per-thread failure. `PartitionError` identifies model output that failed partition validation after the configured correction bound. `ExternalAPIError` identifies an endpoint, transport, or API-envelope failure. The exception object retains its type and descriptive message, including the thread index, without credentials or authorization values. `ThreadResult` is exported from `message_disentaglement`.

Fail-soft mode uses the same bounded concurrency and preserves successful predictions without discarding them when another thread fails. Empty input returns an empty list. Malformed input, invalid settings, and missing credentials still raise before inference. Unexpected internal exceptions also propagate; they are not converted into results. Omitting `fail_soft` or passing `False` retains the original list-of-predictions return type and exception behavior.

The option belongs only to the in-memory library API. The CLI and validator do not enable it. Any CLI partition or external-API failure still returns a non-zero status and leaves no complete prediction file.

Importing `message_disentaglement` does not read configuration, resolve credentials, or perform network activity. Settings and loaded configuration are not process-wide mutable singletons.

## Baseline usage

```bash
python disentangle.py \
  method=baseline \
  input_jsonl=path/to/threads.jsonl \
  output_json=path/to/predictions.jsonl
```

The baseline assigns every message in a thread to `conversation_0`. It performs no network calls and produces byte-identical output for identical input bytes and configuration. The external-LLM method does not have this determinism guarantee.

## Input and output

Input is UTF-8 JSONL with one thread per line. Every thread must have a non-empty `messages` list; every message must have string `text` and `person_id` fields. A thread may also have an optional `hints` list:

```json
{"messages":[{"text":"Hello","person_id":"person_0"},{"text":"Hi","person_id":"person_1"},{"text":"More","person_id":"person_0"}],"hints":[[0,2]]}
```

Each hint is a non-empty list of zero-based integer message indices. Every index must exist in the thread. Booleans, other non-integer values, negative or out-of-range indices, non-list groups, and empty groups are rejected before inference. `hints: []` is equivalent to omitted hints. Singleton groups, repeated indices within one group, and overlapping groups are valid.

A hint is a constraint, not a conversation label: all its messages must receive the same `predicted_conversation_id`. Different hint groups may share a conversation, and unhinted messages may join any conversation. Overlapping hints apply both equality constraints. The model still infers conversation IDs, count, and naming.

The default system prompt states the current groups and this constraint before the initial request. A response that splits a group fails partition validation. The correction feedback names each split group and quotes its messages with bounded text, and every corrected response is checked again. Exhausting `llm.max_correction_attempts` fails the run without a complete prediction file.

The user payload contains only message indices, text, and person IDs. Output is UTF-8 JSONL with one prediction per input thread and only the documented prediction fields; input hints are not copied to output:

```json
{"messages": [{"text": "Hello", "person_id": "person_0", "predicted_conversation_id": "conversation_0"}, {"text": "Hi", "person_id": "person_1", "predicted_conversation_id": "conversation_1"}]}
```

Thread order, message order, text, and person IDs are preserved. Missing output directories are created, and the output path is printed on success. Predictions are written through a temporary file so failed runs do not leave partial output.

For a dataset with at least one hint group, consumers can compute hint-respect rate from input and output alone: `100 * intact_groups / total_groups`. A group is intact when all its referenced messages have one predicted conversation ID. Every successful LLM or baseline prediction keeps 100% of its groups intact. This calculation uses no ground-truth conversation labels.

## Tests

The suite uses `unittest`, `pytest`, temporary local fixtures, fake clients, and mocked HTTP calls. It does not use live credentials or network services:

```bash
python -m unittest discover -s tests -v
python -m pytest -q
```
