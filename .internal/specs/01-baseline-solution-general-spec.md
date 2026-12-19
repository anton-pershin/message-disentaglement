## 01 Baseline solution

### 1. Executive summary

#### 1.1 Spec description
Implement a minimal deterministic baseline that reads label-free JSONL threads and assigns every message in each thread to the same predicted conversation ID. Expose it through `disentangle.py` with validator-owned `input_jsonl` and `output_json` arguments and support for additional Hydra overrides. Preserve thread order, message order, text, and person IDs in the prediction JSONL. The baseline must produce complete, computable full-validation results with no invalid criterion; it need not satisfy the quality thresholds.

#### 1.2 Spec motivation
The baseline provides a known reference implementation for developing and testing the validation service. It verifies the shared execution and prediction contract without introducing model inference, semantic reasoning, or other solution complexity.

#### 1.3 Implementation repos
- `https://github.com/anton-pershin/message-disentaglement` — the only implementation repo.

### 2. Requirement analysis

#### 2.1 Functional requirements
- **FR1 — Label-free input loading.** Provide a root-level `disentangle.py` entry point that accepts Hydra-style `input_jsonl=<path>` and `output_json=<path>` arguments. Read UTF-8 JSONL with one thread object per line. Require a non-empty `messages` list in every thread and string `text` and `person_id` fields in every message. Do not read or require `source_conversation_id`.
- **FR2 — Constant-conversation baseline.** Assign every message in a thread the predicted conversation ID `conversation_0`. Apply no semantic, sequential, model-based, or dataset-specific logic. Predicted IDs from different threads have no relationship.
- **FR3 — Prediction persistence.** Write exactly one prediction object per input thread to `output_json` in UTF-8 JSONL. Each object shall contain only a `messages` list whose message objects contain `text`, `person_id`, and `predicted_conversation_id`. Preserve input thread order, message order, text, and person IDs exactly. Create missing parent directories and print the resulting output path.
- **FR4 — Configuration validation.** Reject missing or empty input/output arguments, unreadable input, malformed JSON, and malformed thread or message structures with descriptive errors and a non-zero exit status. Do not report success or leave a seemingly complete prediction file after a failure.
- **FR5 — Validator compatibility.** Support the invocation `python disentangle.py input_jsonl=<label-free-input-path> output_json=<prediction-path> [solution_overrides]`. Treat `input_jsonl` and `output_json` as the solution's input and output arguments and keep the entry point compatible with validator-provided Hydra overrides.

#### 2.2 Non-functional requirements
- **NFR1 — Determinism.** Identical input bytes and resolved configuration shall produce byte-identical prediction JSONL. The baseline shall use no randomness, clocks, network calls, external inference APIs, or global mutable state.
- **NFR2 — Resource behavior.** Process threads as a stream where practical and use time and additional memory linear in the input size. Do not load external models or datasets.
- **NFR3 — Testability.** Keep input parsing, constant assignment, output serialization, and entry-point orchestration separate. Automated tests shall use small in-memory or temporary-file fixtures without network access.

### 3. Acceptance criteria
- **AC1 — Baseline assignment.** Tests with at least two multi-message threads shall verify that every message receives `conversation_0`, with exactly one prediction record per input thread and the documented message schema.
- **AC2 — Preservation and persistence.** Tests shall verify exact thread order, message order, text, person IDs, UTF-8 JSONL round-trip, parent-directory creation, and the reported output path.
- **AC3 — Determinism and resource behavior.** Repeated execution on identical input shall produce byte-identical output. The implementation shall perform no network or external-model calls.
- **AC4 — Failure behavior.** Tests shall cover missing arguments, malformed JSON, missing or empty `messages`, non-string fields, and unreadable input. Each case shall produce a descriptive error and non-zero exit status without a success report.
- **AC5 — Automated quality checks.** The complete pytest suite shall pass. Black, isort, pylint, and mypy shall pass for the solution package and entry point.
- **AC6 — Full-validation integration.** Using the validation service's registered `default` profile, the baseline revision shall complete full validation with every in-scope metric computed and no criterion having status `invalid`. AC4 and AC5 from the validation spec need not be accepted. The run shall produce `run.json`, completed `result.json`, retained predictions, and a recorded run ID and artifacts location.

### 4. High-level solution design
This spec creates every filter in the constitution pipeline. Highlighted components are new.

```mermaid
flowchart LR
  O["Disentanglement orchestrator"]
  P["Producer<br/>Thread loader"]
  T["Transformer<br/>Constant-conversation baseline"]
  C["Consumer<br/>Prediction writer"]

  O -->|"configuration pipe"| P
  O -->|"configuration pipe"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads"| T
  T -->|"prediction pipe<br/>Messages with conversation_0"| C
  C -->|"result pipe<br/>Output path and execution status"| O

  style O fill:#fff2cc,stroke:#d6b656
  style P fill:#fff2cc,stroke:#d6b656
  style T fill:#fff2cc,stroke:#d6b656
  style C fill:#fff2cc,stroke:#d6b656
```

The component-level flow is:

```mermaid
flowchart LR
  A["Hydra CLI arguments"] --> B["Validate configuration"]
  B --> C["Stream and validate input JSONL"]
  C --> D["Assign conversation_0 to every message"]
  D --> E["Serialize prediction JSONL"]
  E --> F["Report output path"]

  style B fill:#fff2cc,stroke:#d6b656
  style C fill:#fff2cc,stroke:#d6b656
  style D fill:#fff2cc,stroke:#d6b656
  style E fill:#fff2cc,stroke:#d6b656
  style F fill:#fff2cc,stroke:#d6b656
```

Implementation layout:
- `disentangle.py` — thin Hydra orchestrator implementing the validator invocation contract.
- `config/config_disentangle.yaml` — input, output, and logging configuration.
- `message_disentaglement/baseline.py` — input models, validation, constant assignment, and JSONL persistence.
- `tests/test_baseline.py` and `tests/test_disentangle.py` — fixture-based unit and entry-point tests.

The orchestrator contains no assignment or serialization rules. No component receives ground-truth labels, and no external service is required.
