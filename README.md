# message-disentaglement

A pipeline for assigning interleaved messages to conversations. The default method sends each label-free thread to an external OpenAI-compatible LLM and validates the returned JSON partition. An explicit constant-conversation baseline remains available for diagnostics.

## Requirements and installation

Python 3.10 or later is required. Install the runtime HTTP client before using the default method:

```bash
python -m pip install -r requirements.txt
```

The baseline disentanglement logic has no external inference or network calls. Install the runtime dependencies before invoking the shared command-line entry point.

## LLM usage

```bash
python disentangle.py input_jsonl=path/to/threads.jsonl output_json=path/to/predictions.jsonl
```

The default configuration uses:

- Base URL `https://caila.io/api/openai/v1` and model `gpt-6-luna`.
- Low reasoning effort, temperature 0, and at most 8,000 completion tokens per request.
- At most 32 concurrent API requests. Each initial request handles one interleaved message thread.
- Prompt constraints of two or three conversations and at least 10 messages per source conversation.

Resolve the API key from `CAILA_API_KEY`. If that variable is absent, the default resolver reads only the `CAILA_API_KEY` assignment from `~/.config/env/common.sh`; it does not execute the file. Keep credentials out of command-line arguments and shared configuration.

Configuration uses Hydra-style `key=value` overrides. For example:

```bash
python disentangle.py \
  input_jsonl=path/to/threads.jsonl \
  output_json=path/to/predictions.jsonl \
  llm.max_concurrent_requests=16 \
  llm.request_timeout_seconds=90 \
  llm.min_messages_per_conversation=1
```

`OPENAI_BASE_URL` overrides the configured base URL. Additional overrides, including `+key=value`, are accepted for validator compatibility. Defaults are recorded in `config/config_disentangle.yaml`.

The model must return every zero-based input index exactly once. Up to three correction requests are allowed for invalid partitions; configure this bound with `llm.max_correction_attempts`. Invalid output, missing credentials, unavailable APIs, and exhausted HTTP retries cause a non-zero exit status and no complete prediction file.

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
