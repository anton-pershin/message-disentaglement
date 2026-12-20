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

The system template supports `$conversation_range`, `$min_messages_per_conversation`, and `$speakers`. The correction template supports `$missing_indices`, `$duplicate_indices`, and `$last_message_index`. Use `$$` for a literal dollar sign. These are Python `string.Template` substitutions; wire-format keys and error messages remain in code. Settings validate template syntax and allowed placeholder names when constructed.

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

The function uses the configured credential resolver by default. Pass `api_key=<consumer-provided-key>` to supply credentials explicitly. It returns predictions in input order and does not invoke the CLI or spawn a subprocess. All threads are materialized and validated with the JSONL thread validator before credential resolution or external calls. Malformed in-memory input raises a descriptive `ValueError` without inference requests.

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

Input is UTF-8 JSONL with one thread per line. Every thread must have a non-empty `messages` list; every message must have string `text` and `person_id` fields:

```json
{"messages":[{"text":"Hello","person_id":"person_0"},{"text":"Hi","person_id":"person_1"}]}
```

Only message indices, text, and person IDs enter LLM requests. Output is UTF-8 JSONL with one prediction per input thread and only the documented prediction fields:

```json
{"messages": [{"text": "Hello", "person_id": "person_0", "predicted_conversation_id": "conversation_0"}, {"text": "Hi", "person_id": "person_1", "predicted_conversation_id": "conversation_1"}]}
```

Thread order, message order, text, and person IDs are preserved. Missing output directories are created, and the output path is printed on success. Predictions are written through a temporary file so failed runs do not leave partial output.

## Tests

The suite uses `unittest`, `pytest`, temporary local fixtures, fake clients, and mocked HTTP calls. It does not use live credentials or network services:

```bash
python -m unittest discover -s tests -v
python -m pytest -q
```
