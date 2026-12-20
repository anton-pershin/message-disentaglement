## 07 Grouping hints

### 1. Requirement analysis

Issue #7 adds known partial grouping to the existing label-free thread contract. A grouping hint constrains a predicted partition; it does not supply a source-conversation label or a predicted conversation ID. The design is known and needs no open-ended investigation.

- **R1 — Optional input field.** A thread may contain `hints`, a list of grouping hints. Each grouping hint shall be a non-empty list of zero-based integer message indices within the thread range. Boolean, non-integer, negative, and out-of-range indices shall be rejected with the existing thread location in the error. An omitted or empty `hints` list shall preserve existing behavior. Singleton groups, repeated indices within one group, and overlapping groups shall be accepted because each remains a valid equality constraint.
- **R2 — Constraint semantics.** Every index in one grouping hint shall have the same `predicted_conversation_id`. Different hints may share a predicted conversation, and unhinted messages may join any predicted conversation. Overlapping hints therefore impose their equality rules transitively. Hints shall not determine conversation identity, count, or naming.
- **R3 — Up-front prompt guidance.** The default system prompt shall name the current thread's hint groups and explain their constraint before the initial inference request. Add `$grouping_hints` to the supported system-template placeholders. Its value shall be an empty string without hints and a complete prompt fragment with hints, so existing no-hint prompt rendering stays unchanged.
- **R4 — Strict partition validation.** Extend `parse_partition` with optional grouping hints while retaining every existing structural and coverage check. After those checks pass, reject every response that splits one or more hint groups. The error shall name each split group by its input indices. Calling `parse_partition` without hints shall retain its previous behavior.
- **R5 — Correction and exhaustion.** Add `$split_hints` to the supported correction-template placeholders. Correction feedback for a split response shall list the split groups and restate that each group must stay together. Its value shall be empty when no structurally valid response splits a hint, preserving existing feedback text for other failures. Apply hint validation to every initial and corrected response. Exhausting the configured correction bound shall fail with the split-hint error and leave no complete prediction file.
- **R6 — Output and baseline compatibility.** Prediction JSON shall remain unchanged and shall not contain `hints`. The baseline already keeps every hint group intact by assigning one conversation to the whole thread. JSONL loading and the in-memory API shall accept valid hints and reject malformed hints through the shared validator; the baseline CLI retains the same JSONL loading path.
- **R7 — Measurable respect rate.** For a non-empty dataset-wide set of hint groups, hint-respect rate shall be computable as `100 * intact_groups / total_groups` using only input hints and persisted prediction IDs. A group is intact when all its referenced messages have one predicted conversation ID. No ground-truth membership enters this computation. Every successful LLM or baseline prediction shall respect 100% of its groups; no separate validator metric or threshold is added by this spec.
- **R8 — Documentation and project terms.** Document the input schema, validation rules, prompt placeholders, correction behavior, output exclusion, and respect-rate formula in `README.md`. Add **grouping hint** to `.internal/terminology.md` and keep **label-free input thread** consistent with optional hints and the prohibition on ground-truth labels.
- **R9 — Regression and full validation.** Existing tests and static checks shall pass. Full validation shall run against the exact pushed implementation commit with the unchanged registered `default` profile and `solution_overrides=""`. Every project criterion shall be accepted, including VM8 `>= 0.80` and VM9 `>= 0.50`, and the run shall be appended to `.internal/validation-results.md`.

Expected behavior variants:

- **B1 — No constraint:** omitted `hints` and `hints: []` retain existing requests, parsing, output, and correction text.
- **B2 — Intact constraint:** one or more hint groups have one predicted ID per group and are accepted, including merged groups and overlapping groups.
- **B3 — Split constraint:** a structurally complete response assigns different predicted IDs within a group; it is rejected and can enter the bounded correction loop.
- **B4 — Malformed constraint:** the hints container, a group, or an index has an invalid type, a group is empty, or an index is outside the message range; input fails before inference.
- **B5 — Persistent split:** the final permitted response still splits a hint; the run fails without complete output.

### 2. Tests

- **T1 — Shared input validation (R1, B1, B4).** Test omitted, empty, ordinary, singleton, repeated-index, and overlapping hints. Test non-list hints, non-list and empty groups, string/float/boolean indices, negative indices, and an index equal to the message count. Assert descriptive source locations. Prove malformed in-memory input fails before credential resolution or client construction, and malformed JSONL input leaves no output.
- **T2 — Partition constraints (R2, R4, B1–B3).** Test intact groups, merged groups, unhinted messages joined to a hinted conversation, and overlapping groups. Test one and multiple split groups and assert that each error names the relevant indices. Retain all existing no-hint parser cases.
- **T3 — Initial prompt (R3, B1–B2).** Assert byte-for-byte legacy system prompts without hints. With hints, assert that default and custom `$grouping_hints` templates identify the exact groups and explain same-conversation assignment without assigning a conversation ID. Test unsupported-placeholder and invalid-syntax handling for the extended templates.
- **T4 — Correction and exhaustion (R4–R5, B3, B5).** Return a split response followed by an intact response and assert one correction, feedback naming the split group, and a valid prediction. Assert that non-split correction feedback retains its previous exact text. Exhaust correction attempts with split responses and assert a descriptive error. Through the CLI, assert that the final split leaves no prediction file.
- **T5 — Output, baseline, and measurement (R2, R6–R7).** Verify that LLM and baseline outputs retain only `messages` and the documented message fields, with no `hints`. Compute hint-respect rate from input and output fixtures, including intact and deliberately split diagnostic fixtures, and verify 100% for successful transformer and baseline results.
- **T6 — Automated regression checks (R9).** Run the complete unittest and pytest suites, Black, isort, pylint, and mypy using the CI scopes. Tests shall use fake clients or mocked HTTP calls and no live credentials.
- **T7 — Full project acceptance (R9).** Run full validation on the exact pushed commit with `profile=default` and `solution_overrides=""`. Inspect `result.json` for all accepted project criteria and the VM8/VM9 thresholds, then append the run ID, spec, commit, status, and artifacts location to the validation history.

### 3. High-level solution design

The constitution pipeline stays unchanged. The thread-loader producer gains hint validation, and the disentanglement transformer gains hint-aware prompting and partition validation. The prediction-writer consumer and output schema stay unchanged.

```mermaid
flowchart LR
  O["Disentanglement orchestrator"]
  P["Producer<br/>Thread loader<br/>+ grouping-hint validation"]
  T["Transformer<br/>Disentanglement method<br/>+ grouping constraints"]
  C["Consumer<br/>Prediction writer"]

  O -->|"configuration pipe<br/>+ prompt fragments"| P
  O -->|"configuration pipe<br/>+ prompt fragments"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads with optional hints"| T
  T -->|"prediction pipe<br/>Messages with predicted conversation IDs"| C
  C -->|"result pipe<br/>Output path and execution status"| O

  style P fill:#fff2cc,stroke:#d6b656
  style T fill:#fff2cc,stroke:#d6b656
```

The changed component flow is:

```mermaid
flowchart TD
  A["Input thread"] --> B{"Hints valid?"}
  B -->|"no"| C["Descriptive input error before inference"]
  B -->|"yes"| D["Render optional grouping-hint prompt fragment"]
  D --> E["Call selected disentanglement method"]
  E --> F{"Complete partition and all hints intact?"}
  F -->|"yes"| G["Build unchanged prediction without hints"]
  F -->|"no and corrections remain"| H["Render optional split-hint feedback"]
  H --> E
  F -->|"no and correction bound reached"| I["Fail without complete output"]
```

Implementation layout:

- `message_disentaglement/baseline.py` — shared optional-hints validation; existing prediction builder remains the single output-schema boundary.
- `message_disentaglement/llm.py` — optional hint-aware system and correction substitutions, strict split detection, and bounded retry integration.
- `config/config_disentangle.yaml` — optional default prompt fragments appended without changing no-hint rendered wording.
- `tests/test_grouping_hints.py` and existing suites — shared validation, parser, prompt, correction, output, measurement, failure-path, and no-hint regression coverage.
- `README.md` and `.internal/terminology.md` — consumer contract and consistent terms.
- `.internal/validation-results.md` — append-only full-validation evidence.
