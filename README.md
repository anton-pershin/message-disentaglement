# message-disentaglement

A minimal deterministic baseline for assigning interleaved messages to conversations. It uses only the Python standard library and assigns every message in a thread to `conversation_0`.

## Usage

```bash
python disentangle.py input_jsonl=path/to/threads.jsonl output_json=path/to/predictions.jsonl
```

Additional Hydra-style `key=value` overrides, including `+key=value`, are accepted for validator compatibility. The baseline does not require Hydra or other third-party packages. Default argument names are recorded in `config/config_disentangle.yaml`.

Input is UTF-8 JSONL with one thread per line. Every thread must have a non-empty `messages` list; every message must have string `text` and `person_id` fields:

```json
{"messages":[{"text":"Hello","person_id":"person_0"},{"text":"Hi","person_id":"person_1"}]}
```

Output is UTF-8 JSONL with one prediction per input thread and only the documented prediction fields:

```json
{"messages": [{"text": "Hello", "person_id": "person_0", "predicted_conversation_id": "conversation_0"}, {"text": "Hi", "person_id": "person_1", "predicted_conversation_id": "conversation_0"}]}
```

Thread order, message order, text, and person IDs are preserved. Missing output directories are created, and the output path is printed on success. Invalid arguments, unreadable input, malformed JSON, and invalid thread structures produce an error on stderr and a non-zero exit status. Predictions are written through a temporary file so failed runs do not leave partial output.

## Tests

The suite uses `unittest` and temporary local fixtures:

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```
