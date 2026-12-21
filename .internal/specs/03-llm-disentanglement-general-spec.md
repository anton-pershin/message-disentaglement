## 03 LLM disentanglement

### 1. Executive summary

#### 1.1 Spec description

Replace the default constant-conversation assignment with an external-LLM disentanglement transformer. Send each label-free interleaved message thread to an OpenAI-compatible chat-completions endpoint and parse a complete JSON conversation partition. Validate every response, allow bounded correction retries for invalid partitions, process requests concurrently without changing output order, and retain the constant baseline as an explicit diagnostic method. Complete full validation on the registered `default` profile with every project acceptance criterion accepted.

#### 1.2 Spec motivation

The Spec 01 baseline has perfect pairwise recall because it merges all conversations, but its VM8 is `0.5725` and its VM9 is `0.0`. The [disentanglement-quality investigation](../investigations/improve-disentanglement-quality.md) found that whole-thread `gpt-6-luna` partitioning exceeded both quality targets in direct diagnostics. This spec turns that candidate into a tested implementation and requires full-validation certification. The first full run on commit `1832ead7...` exposed a thread that remained invalid after one correction, so the bounded default was revised to three correction attempts before further validation.

#### 1.3 Implementation repos

- `https://github.com/anton-pershin/message-disentaglement` — the management repo and the only solution implementation repo.

### 2. Requirement analysis

#### 2.1 Functional requirements

- **FR1 — Default LLM method.** With only validator-owned `input_jsonl` and `output_json` arguments, `disentangle.py` shall select the external-LLM transformer. Support `method=baseline` for the existing constant-conversation behavior. Reject unknown methods with a descriptive error and no prediction output.
- **FR2 — Whole-thread requests.** Give the LLM only each thread's zero-based message indices, message text, and artificial person IDs. Preserve input order in the request. Never read or send `source_conversation_id`, ground-truth partition information, dataset identity, or retained validator artifacts.
- **FR3 — Model and prompt configuration.** Use an OpenAI-compatible chat-completions request with default base URL `https://caila.io/api/openai/v1`, model `gpt-6-luna`, temperature `0`, low reasoning effort, JSON-object response format, and maximum 8,000 completion tokens. The prompt shall request semantic and sequential disentanglement, unique conversation IDs, ascending message indices, and exactly one assignment for every message. Defaults shall state two or three conversations and at least 10 messages per source conversation. Store all model defaults and the system and correction prompt templates in `config/config_disentangle.yaml` as their single source of truth, and make them configurable without source changes. Preserve the default prompt wording and dynamic substitutions for conversation range, minimum messages per conversation, current-thread person IDs, and correction index feedback.
- **FR4 — Strict partition parsing.** Accept only a JSON object with a `conversations` list. Require unique non-empty string conversation IDs and zero-based integer message indices within the input range. Every input index shall occur exactly once. Do not silently drop, duplicate, invent, or repair assignments. Convert valid partitions to the existing prediction schema without changing message order, text, or person IDs.
- **FR5 — Bounded correction retries.** On an invalid model partition, make at most three correction requests by default using the original conversation, each invalid response, and label-free feedback about missing and duplicate indices. Make the correction limit configurable from zero to three. Parse every response with the same strict rules. If the bounded sequence ends with an invalid response, fail the solution run without a complete-looking prediction file. Do not use quality scores or ground truth to select responses.
- **FR6 — Concurrent execution and stable order.** Use a configurable maximum of 32 concurrent API requests by default. A request slot shall process one interleaved message thread at a time. Preserve input thread order in the output even when requests finish out of order. Additional correction or transient-error requests shall count against the same concurrency limit because they run inside the request slot. The default batch path shall retain its existing exception propagation. Spec 11 defines a library-only opt-in that wraps each ordered prediction or expected per-thread error in a result object; the CLI shall retain the fail-hard path.
- **FR7 — Credential resolution.** Resolve the API key from configurable environment variable `LLM_API_KEY` by default. If it is absent, read only its assignment from configurable file `~/.config/env/common.sh`; support an optional `export` prefix and quoted values without executing the file. When the configured name is the default and `LLM_API_KEY` is absent from both sources, fall back to `CAILA_API_KEY` in the environment and then in the same file. Do not apply the legacy fallback to a custom variable name. Do not print or persist the key. Expand the user path through the system account when `HOME` is absent. Missing credentials shall produce a descriptive error and no prediction output.
- **FR8 — API execution and failure behavior.** Use a real external HTTP client. Give `LLM_BASE_URL` environment configuration first precedence, then retain `OPENAI_BASE_URL` as a compatibility override, and otherwise use the configured `llm.base_url`. When `VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE=1`, fail promptly before an external request. Use bounded timeouts and at most three total HTTP attempts for connection errors, timeouts, HTTP 429, and retryable 5xx responses. Other HTTP errors and malformed API envelopes shall fail clearly. No error shall include the API key or authorization header.
- **FR9 — Prediction persistence.** Retain the existing UTF-8 JSONL schema, complete thread and message coverage, parent-directory creation, output-path report, and temporary-file replacement. Validate all input before starting LLM requests. Any input, credential, API, or partition failure shall remove temporary output and return a non-zero exit status.

#### 2.2 Non-functional requirements

- **NFR1 — Accepted full validation.** The pushed implementation shall complete full validation on the unchanged registered `default` profile with project AC1–AC6 all accepted. VM8 shall be at least `0.80`, and VM9 shall be at least `0.50`. VM6 and VM7 remain diagnostic. Record the run in `.internal/validation-results.md`.
- **NFR2 — Runtime.** The normal solution execution on the registered population shall finish within the validator's 600-second timeout. Keep per-request timeouts, retries, and correction attempts bounded.
- **NFR3 — Credential and data safety.** No credential, authorization header, ground-truth label, or dataset-specific branch shall appear in source-controlled configuration, predictions, logs, tests, or documentation. Unit and CI tests shall use fake clients or mocked HTTP calls and no live credentials.
- **NFR4 — Testability and coupling.** Keep credential resolution, HTTP transport, prompt construction, partition validation, concurrent orchestration, and JSONL persistence separately testable. The baseline method and LLM method shall share input and output filters but no mutable global state.
- **NFR5 — Resource behavior.** Use memory linear in input size and no local model or GPU. Bound the number of active HTTP requests. External inference shall be the only added network activity during normal solution execution.
- **NFR6 — Determinism scope.** Byte-identical output remains required for `method=baseline`. The external-LLM method may vary across identical runs because the provider is non-deterministic; correctness and complete output are required for every successful run.

### 3. Acceptance criteria

- **AC1 — Valid LLM assignment.** Unit tests with fake clients shall verify request contents, default model parameters, configurable prompt constraints, dynamic person IDs, valid JSON partition conversion, and exact message preservation. No ground-truth field may enter a request.
- **AC2 — Strict validation and correction.** Tests shall reject malformed JSON, invalid envelopes, duplicate conversation IDs, missing indices, duplicate indices, non-integer indices, and out-of-range indices. Tests shall prove that bounded correction retries can repair invalid responses, that a single-retry configuration fails after a second invalid response, and that exhausting the default retry bound fails without output.
- **AC3 — Configuration, credentials, and HTTP failures.** Tests shall cover environment and file credential resolution, quoted and `export` assignments, missing credentials, base-URL precedence, forced API unavailability, bounded retries for transient errors, non-retryable HTTP errors, malformed API envelopes, and errors that do not expose credentials.
- **AC4 — Concurrency and persistence.** Tests shall show that concurrent completion does not reorder predictions, configured concurrency limits are validated, all input is validated before inference, baseline behavior remains deterministic, and failures leave no prediction output. The CLI shall reject unknown methods and invalid LLM settings clearly.
- **AC5 — Automated quality checks.** The complete pytest suite shall pass. Black, isort, pylint, and mypy shall pass for the solution package and entry point. Tests shall make no live network calls.
- **AC6 — Full project acceptance.** Run the validator's full CLI against an exact pushed solution commit with `profile=default` and no solution overrides. The completed result shall report every project criterion accepted, including VM8 `≥ 0.80` and VM9 `≥ 0.50`. Append the run ID, spec, solution commit, status, and artifacts location to `.internal/validation-results.md`. If the result is not accepted, continue the linked investigation and implementation before requesting review.

### 4. High-level solution design

The constitution pipeline stays unchanged. The disentanglement transformer and configuration pipe are modified. The external client is encapsulated inside the transformer.

```mermaid
flowchart LR
  O["Disentanglement orchestrator"]
  P["Producer<br/>Thread loader"]
  T["Transformer<br/>External-LLM disentanglement"]
  C["Consumer<br/>Prediction writer"]
  A["OpenAI-compatible<br/>external inference API"]

  O -->|"configuration pipe<br/>method and LLM settings"| P
  O -->|"configuration pipe<br/>method and LLM settings"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads"| T
  T -->|"prediction pipe<br/>Messages with predicted conversation IDs"| C
  C -->|"result pipe<br/>Output path and execution status"| O
  T <-->|"HTTPS JSON partitions"| A

  style O fill:#fff2cc,stroke:#d6b656
  style T fill:#fff2cc,stroke:#d6b656
  style A fill:#fff2cc,stroke:#d6b656
```

The component-level flow is:

```mermaid
flowchart TD
  A["Parse configuration and validate all JSONL input"] --> B{"Method"}
  B -->|"baseline"| C["Constant assignment"]
  B -->|"llm (default)"| D["Resolve credentials without logging them"]
  D --> E["Bounded thread pool<br/>maximum concurrent API requests"]
  E --> F["Build thread prompt and call external client"]
  F --> G{"Strict partition valid?"}
  G -->|"yes"| H["Preserve input order and emit prediction"]
  G -->|"no and attempts remain"| I["Bounded correction request"]
  I --> G
  G -->|"no and retry limit reached"| J["Fail run and remove temporary output"]
  C --> H
```

Implementation layout:

- `disentangle.py` — method selection, configuration validation, all-input validation, and pipeline orchestration.
- `message_disentaglement/baseline.py` — existing label-free loader, constant method, and atomic prediction writer.
- `message_disentaglement/llm.py` — typed LLM settings, credential resolver, OpenAI-compatible HTTP client, prompt builder, strict partition parser, correction retry, and concurrent transformer.
- `config/config_disentangle.yaml` — documented validator-facing defaults for method, model, credentials, task constraints, retries, and concurrency.
- `requirements.txt` — the runtime HTTP client dependency used by the validator's environment preparer.
- `tests/test_llm.py` — fake-client and mocked-HTTP tests for the new behavior.
- Existing CLI and baseline tests — retained contract checks, with successful baseline fixtures selecting `method=baseline` explicitly.

The raw investigation responses and live API credentials are not implementation inputs. The implementation uses only the selected prompt, parsing, concurrency, and failure-handling design.
