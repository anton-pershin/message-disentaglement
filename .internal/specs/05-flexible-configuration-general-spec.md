## 05 Flexible configuration

### 1. Executive summary

#### 1.1 Spec description

Make `config/config_disentangle.yaml` the single source of LLM default settings and prompt templates. Load that configuration in the command-line entry point and apply Hydra-style overrides after loading it. Add provider-neutral credential and base-url environment overrides with the approved compatibility fallbacks. Expose a programmatic API that disentangles in-memory label-free threads without invoking the command-line entry point.

#### 1.2 Spec motivation

Users must edit Python source to change providers or prompts, and duplicated Python and YAML defaults can drift. A single configuration source and an in-memory library API let users adapt and embed the solution without weakening the existing validation, persistence, or credential-safety contracts.

#### 1.3 Implementation repos

- `https://github.com/anton-pershin/message-disentaglement` — the management repo and the only solution implementation repo.

### 2. Requirement analysis

#### 2.1 Functional requirements

- **FR1 — Single-source LLM defaults.** Store every `LLMSettings` default, including the system-prompt and correction-feedback templates, in `config/config_disentangle.yaml`. Python code shall not duplicate these values. Building default settings, loading a configuration file, and running the CLI shall resolve the same defaults. Change the default `llm.api_key_env` to `LLM_API_KEY`; retain base URL `https://caila.io/api/openai/v1` and all other current defaults.
- **FR2 — Configuration loading and overrides.** The CLI shall load `config/config_disentangle.yaml` independently of its current working directory and merge `key=value` and `+key=value` arguments over the loaded values. Support nested `llm.*` overrides with the existing type conversion and validation. Ignore unrelated validator and Hydra overrides as before. Required input and output paths shall be checked after this merge. A programmatic settings loader shall accept another YAML file without changing the process-wide configuration.
- **FR3 — Prompt rendering and bounded literal scope.** Render the system template with conversation range, minimum messages per conversation, and sorted thread person IDs. Render correction feedback with missing indices, duplicate indices, and the last expected zero-based index. The default rendered text shall preserve the current wording. Only prompt templates and LLM defaults move to configuration; wire-format keys, error messages, and log messages remain in code. Validate template syntax and allowed placeholder names when settings are constructed, before thread execution. Invalid placeholders shall produce a `ValueError` that names the configuration key and invalid placeholder.
- **FR4 — Credential compatibility.** Check the configured `llm.api_key_env` environment variable first and then its assignment in `llm.api_key_file`. When the configured name is the default `LLM_API_KEY` and neither source supplies it, check `CAILA_API_KEY` in the environment and then in the same file. Do not apply this legacy fallback to a custom environment-variable name. Preserve safe parsing of optional `export` prefixes, quoted values, comments, and user-path expansion. An unreadable file shall not prevent a later environment fallback. Missing or invalid credentials shall produce descriptive errors without exposing credential values.
- **FR5 — Base-url precedence.** Select the first non-empty value from `LLM_BASE_URL`, `OPENAI_BASE_URL`, and configured `llm.base_url`. Keep these environment variables out of the YAML file. Preserve trailing-slash handling and bounded HTTP behavior.
- **FR6 — Programmatic library use.** Let consumers construct settings with selected values or load them from YAML, including custom prompt templates and provider settings. Provide a public function that accepts an iterable of in-memory label-free threads and returns predictions in input order by default. The default shall retain fail-hard exception propagation. The keyword-only `fail_soft=True` option defined in Spec 11 shall instead return ordered public thread-result objects that isolate expected per-thread partition and external-API errors. Materialize and validate every thread through the same thread validator as the JSONL loader before credential resolution or any external call in either mode; malformed input shall produce a descriptive `ValueError`. Invalid settings, missing credentials, and unexpected internal errors shall still raise. The function shall accept an explicit API key or invoke the configured resolver when no key is supplied. It shall not import or invoke `disentangle.py`, parse CLI arguments, or spawn a subprocess. Importing `message_disentaglement` shall not read configuration, resolve credentials, perform network activity, or create mutable global settings.
- **FR7 — Retained contracts.** Preserve JSONL input and output schemas, strict partition validation and correction bounds, concurrent output ordering, atomic persistence, `method=baseline` byte determinism, `VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE=1`, and temporary-output cleanup.

#### 2.2 Non-functional requirements

- **NFR1 — Testability and isolation.** Keep YAML loading, override merging, settings validation, prompt rendering, credential resolution, HTTP transport, and pipeline orchestration separately testable. Unit tests shall use temporary files, fake clients, or mocked HTTP calls and shall make no live network requests.
- **NFR2 — Credential and data safety.** Do not commit or expose API keys, authorization headers, ground-truth labels, or user credential-file contents. Configuration errors may identify variable names and paths but never credential values.
- **NFR3 — Runtime and resource behavior.** Preserve bounded request counts, timeouts, concurrency, and memory linear in input size. Configuration loading shall add no network activity.
- **NFR4 — Accepted full validation.** Complete full validation on the unchanged registered `default` profile with `solution_overrides=""`. Every criterion shall be accepted, including VM8 `≥ 0.80` and VM9 `≥ 0.50`. Append the run to `.internal/validation-results.md`.

### 3. Acceptance criteria

- **AC1 — Configuration and precedence.** Tests shall prove that default settings equal the YAML values, another YAML file can supply settings, the CLI loads YAML, and ordinary and `+` command-line overrides take precedence. Tests shall cover unknown keys, invalid values, missing required paths, and independence from the current working directory.
- **AC2 — Environment compatibility.** Tests shall cover the complete `LLM_API_KEY` environment/file and `CAILA_API_KEY` environment/file fallback order, custom credential-variable behavior, unreadable files, and secret-free errors. Mocked HTTP tests shall cover `LLM_BASE_URL` over `OPENAI_BASE_URL` over `llm.base_url`, including configured-only behavior.
- **AC3 — Prompt and library contracts.** Fake-client tests shall verify unchanged default prompt wording and every dynamic substitution, including exact and ranged conversation counts, non-default minimum message counts, two-speaker and fallback speaker text, and correction feedback with missing and duplicate indices. Constructor tests shall cover unsupported placeholders and invalid template syntax for both templates. Programmatic-use tests shall construct and load custom settings, use custom prompts and provider settings, supply an explicit key and resolver-provided key, and run on in-memory threads without the CLI or live network. Malformed in-memory threads shall fail before credential resolution or HTTP construction, including when a valid thread precedes an invalid thread. Import tests shall prove that package import does not load configuration.
- **AC4 — Regression and quality checks.** Existing schema, baseline-determinism, strict parsing, correction, ordering, forced-unavailability, and failure-cleanup tests shall pass. The complete pytest suite, Black, isort, pylint, and mypy shall pass.
- **AC5 — Full project acceptance.** Run the full validator against the exact pushed implementation commit with `profile=default` and `solution_overrides=""`. Record a completed run with every project criterion accepted and the required VM8 and VM9 thresholds in `.internal/validation-results.md`.

### 4. High-level solution design

The constitution pipeline stays unchanged. The configuration pipe gains a YAML loader and an override merger. The transformer receives immutable settings whose defaults come from that pipe. A public library facade constructs the existing transformer directly for in-memory threads.

```mermaid
flowchart LR
  Y["YAML configuration<br/>single LLM default source"]
  M["Override merger"]
  S["Immutable LLM settings"]
  O["CLI orchestrator"]
  L["Library facade"]
  T["External-LLM transformer"]
  R["Credential resolver"]
  C["OpenAI-compatible client"]
  P["Ordered predictions"]

  Y --> M
  M --> S
  S --> O
  S --> L
  O --> T
  L --> T
  R --> C
  C --> T
  T --> P

  style Y fill:#fff2cc,stroke:#d6b656
  style M fill:#fff2cc,stroke:#d6b656
  style S fill:#fff2cc,stroke:#d6b656
  style L fill:#fff2cc,stroke:#d6b656
```

The credential and base-url fallback flows are:

```mermaid
flowchart TD
  A["Configured api_key_env"] --> B{"Environment value?"}
  B -->|"yes"| K["Use credential"]
  B -->|"no"| C{"Assignment in api_key_file?"}
  C -->|"yes"| K
  C -->|"no and default LLM_API_KEY"| D{"CAILA_API_KEY in environment?"}
  D -->|"yes"| K
  D -->|"no"| E{"CAILA_API_KEY in api_key_file?"}
  E -->|"yes"| K
  E -->|"no"| F["Descriptive credential error"]

  U["LLM_BASE_URL"] --> V{"Non-empty?"}
  V -->|"yes"| Z["Selected base URL"]
  V -->|"no"| W["OPENAI_BASE_URL"]
  W --> X{"Non-empty?"}
  X -->|"yes"| Z
  X -->|"no"| Y["Configured llm.base_url"] --> Z
```

Implementation layout:

- `message_disentaglement/configuration.py` — YAML loading, deep-copy override merging, and default-path resolution without import-time file access.
- `message_disentaglement/llm.py` — YAML-backed immutable settings, constructor-time template validation, safe credential fallback, base-url selection, template rendering, and existing HTTP and transformer behavior.
- `message_disentaglement/baseline.py` — existing JSONL and baseline components plus the shared label-free thread validator.
- `message_disentaglement/api.py` — public in-memory disentanglement facade with all-input validation before explicit or resolved credentials are used.
- `disentangle.py` — thin CLI orchestration over loaded configuration.
- `config/config_disentangle.yaml` — the only LLM default values and prompt templates.
- `tests/test_configuration.py` and existing tests — isolated configuration, environment, library, and regression checks.
