## 13 Split-hint message text

### 1. Requirement analysis

Issue #13 requires correction feedback to show the content of each split grouping hint. The current `$split_hints` value contains only message indices. The model must find those messages in the original payload before it can reconsider the split. The design is known and needs no open-ended investigation. This spec extends the rendering introduced by [Spec 07](07-grouping-hints-kiss-spec.md).

- **R1 — Split-hint message content.** When a structurally valid response splits one or more grouping hints, `$split_hints` shall identify every split group and include each referenced message's zero-based `index`, `person_id`, and `text`. Keep the existing index-list feedback and same-conversation instruction. Retain the input hint order and each group's index order.
- **R2 — Bounded text and repeated indices.** Limit each rendered message text to 200 characters. For longer text, render the first 197 characters followed by `...`, so the rendered text value has at most 200 characters. Render a repeated index only once in a group's message list, at its first occurrence. Keep the original indices in the group's index list. An index shared by different split groups shall occur in each group's message list so every group remains self-contained. Rendering work and added prompt size shall be linear in the number of retained group-index pairs, with at most 200 text characters per pair.
- **R3 — Safe and clear serialization.** Render the quoted message data as JSON with Unicode preserved. JSON string escaping shall keep quotes, backslashes, and line breaks inside message text from changing the feedback structure. Short and empty text shall remain unchanged.
- **R4 — Existing template compatibility.** Keep `$split_hints` as the only correction placeholder for this feedback. Existing `correction_feedback_template` overrides shall work without new placeholders or configuration keys. Its value shall remain empty when no structurally valid response splits a hint. Other correction substitutions and their text shall remain unchanged.
- **R5 — Initial-prompt scope.** Keep `$grouping_hints` and the default system prompt unchanged. Issue #13 makes message text in the initial grouping-hint fragment optional; the KISS scope changes correction feedback only.
- **R6 — Unchanged contracts.** Do not change input validation, partition validation, split detection, correction-attempt bounds, external requests other than the rendered correction content, prediction output, or the prediction schema. Final split-hint `PartitionError` messages shall retain their current index-only form.
- **R7 — Documentation.** Update `README.md` with the `$split_hints` message fields, 200-character limit, repeated-index behavior, JSON rendering, empty-value conditions, and unchanged `$grouping_hints` behavior. Add no terminology and do not revise the constitution or validation spec.
- **R8 — Regression and full validation.** Existing and new tests and static checks shall pass. Run full validation against the exact pushed implementation commit with the unchanged registered `default` profile and `solution_overrides=""`. Every project criterion shall be accepted, including VM8 `>= 0.80` and VM9 `>= 0.50`. Append the run to `.internal/validation-results.md`.

Expected behavior variants:

- **B1 — No split hints:** no hints, intact hints, or a structurally invalid response produces an empty `$split_hints` value and unchanged correction text.
- **B2 — One split group:** feedback contains the group indices and one JSON message object per unique referenced index, with index, sender, and text.
- **B3 — Several and overlapping split groups:** feedback contains every split group in input order. Shared messages occur in each applicable group.
- **B4 — Long and escaped text:** text longer than 200 characters is truncated with `...`; Unicode, quotes, backslashes, line breaks, and empty text remain valid JSON string content.
- **B5 — Repeated indices:** the group index list retains repetitions, but its quoted message list contains each index once.
- **B6 — Custom templates:** existing templates with or without `$split_hints` retain their supported substitution behavior and need no changes.

### 2. Tests

- **T1 — Single-group correction content (R1–R3, B2).** Use a fake client that first splits and then repairs a hint. Assert that correction feedback retains the index list and same-conversation instruction and includes the exact index, `person_id`, and text for every hinted message.
- **T2 — Multiple and overlapping groups (R1–R2, B3).** Split several groups, including overlapping groups. Assert input group order, complete self-contained message lists, and one occurrence of a shared message in each applicable group.
- **T3 — Truncation and JSON escaping (R2–R3, B4).** Cover text lengths of 199, 200, and 201 characters and a longer Unicode string. Assert the 200-character limit and exact 197-character-plus-`...` rule. Include quotes, backslashes, line breaks, and empty text; decode the embedded JSON and compare its fields with the expected values.
- **T4 — Repeated indices (R2, B5).** Use a split hint with a repeated index. Assert that the original index list retains the repetition and the message list contains one object for that index.
- **T5 — Template and no-split compatibility (R4–R6, B1, B6).** Retain exact legacy correction-text tests for failures without split hints. Test custom templates with and without `$split_hints`. Assert empty substitution for no hints, intact hints, and structurally invalid responses. Assert byte-for-byte unchanged `$grouping_hints` rendering and unchanged final prediction fields.
- **T6 — Automated regression checks (R6, R8).** Run the complete unittest and pytest suites, Black, isort, pylint, and mypy using the CI scopes. Tests shall use fake clients or mocked HTTP calls and no live credentials.
- **T7 — Full project acceptance (R8).** Run full validation on the exact pushed commit with `profile=default` and `solution_overrides=""`. Inspect `result.json` for all accepted project criteria and the VM8/VM9 thresholds. Append the run ID, spec, commit, status, and artifacts location to the validation history.

### 3. High-level solution design

The constitution pipeline stays unchanged. Only prompt-fragment construction inside the disentanglement transformer changes. The producer, consumer, external client, correction loop, and prediction schema stay unchanged.

```mermaid
flowchart LR
  O["Disentanglement orchestrator"]
  P["Producer<br/>Thread loader"]
  T["Transformer<br/>Disentanglement method<br/>+ quoted split-hint feedback"]
  C["Consumer<br/>Prediction writer"]

  O -->|"configuration pipe"| P
  O -->|"configuration pipe"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads"| T
  T -->|"prediction pipe<br/>Messages with predicted conversation IDs"| C
  C -->|"result pipe<br/>Output path and execution status"| O

  style T fill:#fff2cc,stroke:#d6b656
```

The changed component flow is:

```mermaid
flowchart TD
  A["Structurally valid response with split hints"] --> B["Select split groups in input order"]
  B --> C["Keep original group indices"]
  C --> D["Select unique message indices per group"]
  D --> E["Limit each message text to 200 characters"]
  E --> F["Serialize index, person_id, and text as JSON"]
  F --> G["Substitute into existing $split_hints placeholder"]
  G --> H["Use unchanged bounded correction loop"]
```

Implementation layout:

- `message_disentaglement/llm.py` — pass the current thread's messages to split-hint rendering, build self-contained group message data, truncate text, and serialize it with JSON. Keep split detection and all other rendering separate.
- `tests/test_grouping_hints.py` — fake-client coverage for message content, truncation, escaping, group ordering, overlaps, repeated indices, custom templates, and unchanged behavior.
- `README.md` — document the correction-fragment rendering and retained initial-prompt behavior.
- `.internal/validation-results.md` — append-only full-validation evidence.
