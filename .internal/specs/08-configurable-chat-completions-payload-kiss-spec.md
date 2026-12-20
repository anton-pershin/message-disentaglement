## 08 Configurable chat-completions payload

### 1. Requirement analysis

Issue #8 requires provider-specific chat-completions body parameters without changes to `llm.py`. The design is known and needs no open-ended investigation. The change extends the configuration pipe and the external client inside the disentanglement transformer; it does not change the pipeline or inference architecture.

- **R1 — Extra request-body parameters.** Add `llm.extra_body_parameters`, a mapping whose entries are merged into the top-level chat-completions JSON body. Its YAML default shall be an empty mapping. Support nested JSON objects, arrays, strings, numbers, booleans, and null values so configurations can supply fields such as `chat_template_kwargs: {"enable_thinking": false}` and the legacy `max_tokens` field. An omitted or empty mapping shall produce the existing request body without an `extra_body_parameters` wrapper or key.
- **R2 — Optional reasoning fields.** Retain YAML defaults `llm.reasoning_effort: low` and `llm.max_completion_tokens: 8000`. Allow either setting to be null or an empty or whitespace-only string. In those cases, store the normalized value as `None` and omit the corresponding request-body key. A present reasoning effort shall be a non-empty string; a present maximum completion-token value shall be a positive integer and shall reject booleans. Each field shall be independently omittable.
- **R3 — Equivalent configuration interfaces.** Apply R1 and R2 through YAML files, Hydra-style CLI overrides, `LLMSettings.from_mapping()`, and direct Python construction. Direct Python construction shall distinguish an omitted argument, which inherits the YAML default, from an explicit null or empty value, which disables that optional field. For CLI overrides, support `null` and an empty value for both optional fields. Parse `llm.extra_body_parameters` inline override values as YAML mappings and parse nested overrides below that key as typed YAML scalar or collection values. Ordinary and `+` override forms shall retain their existing precedence. Other configuration keys shall retain their existing conversion behavior.
- **R4 — Validation and safe errors.** Require `llm.extra_body_parameters` to be a mapping with non-empty string keys at every object level and JSON-serializable values, including finite numbers only. Reject mappings that contain any reserved request field: `model`, `temperature`, `reasoning_effort`, `messages`, `response_format`, or `max_completion_tokens`. This rejection shall apply even when the corresponding optional standard field is omitted. Other provider-specific fields, including `max_tokens`, shall remain valid. Validate settings before inference. Errors shall identify the invalid configuration key or reserved field name without including extra-body values.
- **R5 — Request and prediction compatibility.** Build one standard payload and then merge validated extra parameters without mutating caller-owned messages or settings. The external client shall revalidate and deep-copy its settings when constructed; later in-place changes to the caller's extra-body mapping shall not alter that client's requests. With unchanged defaults, the complete request body shall equal the previous body. Optional omission shall remove keys rather than send null or empty values. Preserve base-url and credential handling, bounded HTTP behavior, prompt rendering, strict JSON-object response format, partition parsing and correction, and prediction schemas.
- **R6 — Consumer documentation.** Document the YAML, CLI, and Python forms; null and empty semantics; reserved fields; and a vLLM example that disables Qwen thinking, omits unsupported standard fields, and optionally uses `max_tokens`. Add the empty mapping to the shared YAML defaults without adding credentials or deployment-specific values to the default endpoint configuration.
- **R7 — Regression and full validation.** Existing tests and static checks shall pass. Full validation shall run against the exact pushed implementation commit with the unchanged registered `default` profile and `solution_overrides=""`. Every project criterion shall be accepted, including VM8 `>= 0.80` and VM9 `>= 0.50`, and the run shall be appended to `.internal/validation-results.md`.

Expected behavior variants:

- **B1 — Default request:** no new settings are supplied; reasoning effort remains `low`, maximum completion tokens remains `8000`, and no extra body fields appear.
- **B2 — Extra parameters:** one or more provider-specific fields, including nested `chat_template_kwargs`, appear at the top level while standard fields retain their configured values.
- **B3 — Optional omission:** either or both optional standard fields are null, empty, or whitespace-only; exactly those keys are absent from the request.
- **B4 — vLLM-compatible request:** unsupported standard fields are omitted, `chat_template_kwargs.enable_thinking` is false, and an optional legacy `max_tokens` value is present without `max_completion_tokens`.
- **B5 — Invalid configuration:** the extra mapping, one of its keys or values, or a present optional field is invalid, or an extra field overlaps a reserved request field; settings fail before HTTP with a safe descriptive error.
- **B6 — Interface parity:** equivalent YAML, CLI, mapping-based, and direct Python settings produce the same payload.

### 2. Tests

- **T1 — Defaults and source of truth (R1–R2, R5, B1).** Assert that default settings still equal the YAML mapping, including `extra_body_parameters: {}`. Compare the complete default HTTP JSON body with the legacy six-field body and retain the existing prompt and prediction assertions.
- **T2 — YAML, CLI, and Python normalization (R1–R3, B2–B4, B6).** Load equivalent configurations through a temporary YAML file, ordinary and `+` CLI overrides, `from_mapping()`, and direct construction. Cover typed nested mappings, booleans, arrays, null values, `max_tokens`, independent null and empty omission, whitespace-only values, and omitted-versus-explicit constructor arguments. Assert equal resolved settings and request bodies.
- **T3 — Payload merge and compatibility (R1–R2, R5, B1–B4).** Use mocked HTTP calls to assert top-level merging, independent key omission, the complete vLLM-shaped payload, and absence of an `extra_body_parameters` wrapper. Verify that repeated requests and caller inputs are not mutated, client construction rejects invalid changes made after settings construction, and later valid changes do not change the client's settings snapshot. Verify that existing base-url, credential, retry, response-envelope, correction, and strict-parser tests remain unchanged.
- **T4 — Invalid values and safe failures (R2, R4, B5).** Test non-mapping extras, empty and non-string keys at every object level, unsupported values, non-finite numbers, every reserved field, invalid present reasoning efforts, invalid present token limits, and malformed inline YAML. Assert failures occur during settings construction or loading, before HTTP. Include secret-like extra values in error tests and assert that those values never appear in error strings.
- **T5 — Documentation and consumer example (R6).** Check the documented example against the same settings and payload used in T2–T3. Confirm that shared defaults contain no provider-specific endpoint or credential values.
- **T6 — Automated regression checks (R5, R7).** Run the complete unittest and pytest suites, Black, isort, pylint, and mypy using the CI scopes. Tests shall use fake clients or mocked HTTP calls and no live credentials.
- **T7 — Full project acceptance (R7).** Run full validation on the exact pushed commit with `profile=default` and `solution_overrides=""`. Inspect `result.json` for all accepted project criteria and the VM8/VM9 thresholds, then append the run ID, spec, commit, status, and artifacts location to the validation history.

### 3. High-level solution design

The constitution pipeline stays unchanged. The disentanglement orchestrator resolves the extended configuration, and the disentanglement transformer uses the resulting settings in its encapsulated external client. Thread loading and prediction writing stay unchanged.

```mermaid
flowchart LR
  O["Disentanglement orchestrator<br/>+ payload configuration"]
  P["Producer<br/>Thread loader"]
  T["Transformer<br/>Disentanglement method<br/>+ configurable request body"]
  C["Consumer<br/>Prediction writer"]

  O -->|"configuration pipe<br/>+ optional and extra body fields"| P
  O -->|"configuration pipe<br/>+ optional and extra body fields"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads"| T
  T -->|"prediction pipe<br/>Messages with predicted conversation IDs"| C
  C -->|"result pipe<br/>Output path and execution status"| O

  style O fill:#fff2cc,stroke:#d6b656
  style T fill:#fff2cc,stroke:#d6b656
```

The changed configuration and payload flow is:

```mermaid
flowchart TD
  Y["YAML defaults<br/>reasoning_effort: low<br/>max_completion_tokens: 8000<br/>extra_body_parameters: empty"] --> M["CLI or Python values"]
  M --> V{"Settings valid?"}
  V -->|"no"| E["Safe configuration error before inference"]
  V -->|"yes"| S["Standard payload fields"]
  S --> O{"Optional values present?"}
  O -->|"no"| X["Omit null or empty keys"]
  O -->|"yes"| K["Include configured values"]
  X --> B["Merge extra entries at top level"]
  K --> B
  B --> R["Existing bounded HTTP request"]
```

Implementation layout:

- `message_disentaglement/llm.py` — optional-field normalization, extra-body validation, client-side settings snapshots, and payload construction in `LLMSettings` and `OpenAICompatibleClient`.
- `message_disentaglement/configuration.py` — scoped typed parsing for optional-field and extra-body CLI overrides; all other override conversion stays unchanged.
- `config/config_disentangle.yaml` — the empty extra-body default and retained reasoning defaults.
- `tests/test_llm.py` and `tests/test_configuration.py` — payload, normalization, interface-parity, validation, safety, and regression coverage.
- `README.md` — provider-neutral configuration contract and vLLM example.
- `.internal/validation-results.md` — append-only full-validation evidence.
