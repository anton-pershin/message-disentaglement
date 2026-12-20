## 11 Fail-soft batch mode

### 1. Requirement analysis

Issue #11 requires per-thread error isolation for batch calls to the in-memory library API. The design is known and needs no open-ended investigation. The change adds an opt-in result mode to the existing concurrent transformer and public library facade. It does not change the CLI, prediction schema, prompts, partition validation, retry bounds, or registered validation profile.

- **R1 — Explicit opt-in.** Add a keyword-only `fail_soft: bool = False` argument to `disentangle_threads`. With the default or an explicit false value, return `list[Prediction]` and retain the current exception behavior. With `fail_soft=True`, return `list[ThreadResult]`. Use type overloads so literal flag values retain a precise public return type.
- **R2 — Ordered result contract.** Return exactly one `ThreadResult` for every input thread when all failures are expected per-thread execution errors. Results shall retain input order. Each immutable result shall contain the zero-based `thread_index` and exactly one of `prediction` or `error`; the other field shall be `None`. A successful prediction shall preserve the exact thread order, message order, text, and person IDs required by the existing prediction contract.
- **R3 — Public error identity.** Export `ThreadResult` from `message_disentaglement` with `disentangle_threads` and `LLMSettings`. Capture only `PartitionError` and `ExternalAPIError` as result errors. Preserve the concrete exception object and type, its descriptive message, and the existing `Thread <index>` prefix. The result index and list position shall both identify the failed input. Errors shall not expose credentials or authorization headers.
- **R4 — Existing concurrency and isolation.** Reuse the transformer's bounded `ThreadPoolExecutor` and indexed transformation. In fail-soft mode, an expected failure shall not discard successful results or prevent other input threads from receiving results. Additional correction and HTTP attempts shall retain their existing limits and count against the same request-slot concurrency.
- **R5 — Fail-fast boundaries.** Materialize and validate all input before credential resolution or external calls in either mode. Invalid settings and missing credentials shall still raise before inference. Unexpected internal exceptions shall propagate and shall not be converted into `ThreadResult` objects. Empty input shall return an empty result list without inference requests.
- **R6 — Fail-hard and CLI compatibility.** The default library path shall continue to use the existing `executor.map` exception propagation and queued-request cancellation. The CLI shall always use this default path. Any partition or external-API failure shall retain its non-zero CLI exit status, descriptive error, temporary-output cleanup, and absence of a complete-looking prediction file, including `VALIDATION_FORCE_EXTERNAL_API_UNAVAILABLE=1`. Add no fail-soft configuration key to the CLI or validator.
- **R7 — Documentation and project consistency.** Document the library flag, result fields, error handling, fallback use, and unchanged CLI behavior in `README.md`. Add **thread result** to `.internal/terminology.md`. Keep Specs 03 and 05 consistent with the library-only opt-in and retained CLI contract.
- **R8 — Regression and full validation.** Existing tests and static checks shall pass. Full validation shall run against the exact pushed implementation commit with the unchanged registered `default` profile and `solution_overrides=""`. Every project criterion shall be accepted, including VM8 `>= 0.80` and VM9 `>= 0.50`, and the run shall be appended to `.internal/validation-results.md`.

Expected behavior variants:

- **B1 — Default batch:** `fail_soft` is omitted or false; successful calls return predictions and the first expected failure observed through the existing ordered executor mapping raises out of the call.
- **B2 — Fail-soft success:** all threads succeed; ordered results contain predictions and no errors.
- **B3 — Fail-soft mixed batch:** successful threads, partition failures, and external-API failures occur in one call; every input position receives the appropriate result and all expected error types remain distinguishable.
- **B4 — Empty batch:** fail-soft mode returns `[]` and makes no inference request.
- **B5 — Setup failure:** malformed input, invalid settings, or missing credentials raise before inference instead of producing per-thread results.
- **B6 — Unexpected failure:** an exception other than `PartitionError` or `ExternalAPIError` propagates in fail-soft mode.
- **B7 — CLI failure:** the CLI retains fail-hard behavior and leaves no prediction output after an expected failure.

### 2. Tests

- **T1 — Public mixed-result contract (R1–R4, B2–B3).** Use a thread-aware fake client with successes, an exhausted invalid partition, and an external-API failure at different indices. Assert one ordered immutable result per input, exact indices, exactly one populated outcome field, concrete error types and messages, and complete message preservation for every success. Assert `ThreadResult` is exported from the package root. Include an all-success call.
- **T2 — Bounded concurrency and completion (R3–R4, B3).** Use concurrent fake responses that finish out of order and include expected failures. Assert stable result order, the configured worker bound, actual overlap, and processing of every input despite expected failures. Retain existing correction and HTTP bound tests.
- **T3 — Default fail-hard behavior (R1, R4, R6, B1).** Call the public API and transformer with the flag omitted and explicitly false. Assert the original prediction return type on success and `PartitionError` or `ExternalAPIError` propagation on failure. Retain the queued-request cancellation test and verify that no result list substitutes for the exception.
- **T4 — Empty and setup cases (R5, B4–B5).** Assert fail-soft empty input returns `[]` without inference. Test malformed input after a valid thread before credential resolution or client construction, invalid settings before client execution, and missing credentials before inference. None of these cases shall return a partial result list.
- **T5 — Unexpected exception boundary and safety (R3, R5, B6).** Make a fake client raise `RuntimeError` and assert that it propagates in fail-soft mode. Use secret-like credential fixtures in expected-error tests and assert that returned error strings contain neither credentials nor authorization values.
- **T6 — Unchanged CLI failure (R6, B7).** Retain invalid-partition cleanup tests and add a forced-external-unavailability CLI test. Assert non-zero status, a descriptive error, and no prediction file. Assert that the CLI transformer invocation does not enable fail-soft mode.
- **T7 — Documentation and specifications (R7).** Check the public example against the implemented field names and failure-handling rules. Confirm that no CLI configuration key or output-schema change is documented.
- **T8 — Automated regression checks (R8).** Run the complete unittest and pytest suites, Black, isort, pylint, and mypy using the CI scopes. Tests shall use fake clients or mocked HTTP calls and no live credentials.
- **T9 — Full project acceptance (R8).** Run full validation on the exact pushed commit with `profile=default` and `solution_overrides=""`. Inspect `result.json` for all accepted project criteria and the VM8/VM9 thresholds, then append the run ID, spec, commit, status, and artifacts location to the validation history.

### 3. High-level solution design

The constitution pipeline stays unchanged. The library facade and disentanglement transformer gain an alternate result path. The CLI orchestrator, external client, prediction writer, and output schema stay unchanged.

```mermaid
flowchart LR
  Y["YAML configuration<br/>unchanged"]
  S["Immutable LLM settings"]
  O["CLI orchestrator<br/>fail-hard only"]
  L["Library facade<br/>+ fail_soft flag"]
  T["External-LLM transformer<br/>+ ordered thread results"]
  P["Ordered predictions"]
  R["Ordered thread results"]

  Y --> S
  S --> O
  S --> L
  O -->|"fail_soft=false"| T
  L -->|"false or true"| T
  T -->|"default"| P
  T -->|"opt-in"| R

  style L fill:#fff2cc,stroke:#d6b656
  style T fill:#fff2cc,stroke:#d6b656
  style R fill:#fff2cc,stroke:#d6b656
```

The changed component flow is:

```mermaid
flowchart TD
  A["Validate every input and resolve setup"] --> B{"fail_soft?"}
  B -->|"no"| C["Existing indexed executor mapping"]
  C -->|"success"| D["Ordered predictions"]
  C -->|"any failure"| E["Existing exception propagation"]
  B -->|"yes"| F["Indexed executor mapping with expected-error boundary"]
  F --> G{"Per-thread outcome"}
  G -->|"prediction"| H["ThreadResult with prediction"]
  G -->|"PartitionError or ExternalAPIError"| I["ThreadResult with typed error"]
  G -->|"unexpected exception"| J["Propagate exception"]
  H --> K["Ordered ThreadResult list"]
  I --> K
```

Implementation layout:

- `message_disentaglement/llm.py` — immutable `ThreadResult`, typed `transform_many` overloads, and the narrow expected-error capture around the existing indexed transformation.
- `message_disentaglement/api.py` — keyword-only flag, typed public overloads, and unchanged setup before the selected transformer path.
- `message_disentaglement/__init__.py` — public `ThreadResult` export.
- `tests/test_fail_soft.py` and existing suites — mixed outcomes, concurrency, error boundaries, setup, empty input, fail-hard compatibility, credential safety, and CLI regression checks.
- `README.md`, `.internal/terminology.md`, and Specs 03 and 05 — consistent public and retained contracts.
- `.internal/validation-results.md` — append-only full-validation evidence.
