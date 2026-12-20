## message-disentaglement constitution spec

### 1. Executive summary

#### 1.1. Project description
message-disentanglement is a solution project for recovering conversation membership in interleaved message threads. It will provide configurable methods that accept a thread without its source-conversation labels and assign every message to a predicted conversation. The methods may use message text, message order, and artificial person IDs, but must not use ground-truth membership labels. Predictions will have a machine-readable format supported by the independent validation subproject.

#### 1.2. Project motivation
Interleaved threads contain several conversations whose participants may overlap, so person IDs do not necessarily identify conversation membership. Solving this task requires semantic and sequential reasoning and provides a reproducible benchmark for comparing message-disentanglement methods across different data sources.

#### 1.3. Implementation repos
- `https://github.com/anton-pershin/message-disentaglement` — management repo and the only solution implementation repo.

#### 1.4. Architecture type
Pipeline architecture.

#### 1.5. Execution mode
Autonomous.

### 2. Requirement analysis

#### 2.1. Functional requirements
- **FR1 — Thread input.** The solution shall read one or more interleaved message threads from a configured input. Each thread shall contain ordered messages with text and artificial person IDs. Input threads shall not contain ground-truth source-conversation labels but they may optionally contain grouping hints. Any dataset conforming to the documented input schema shall be supported without dataset-specific implementation changes.
- **FR2 — Message assignment.** The solution shall assign every message in each thread to exactly one predicted conversation. Equal predicted conversation IDs shall denote membership in the same conversation within a thread. The solution shall preserve input thread order, message order, and message content. Predicted IDs need not equal ground-truth label strings.
- **FR3 — Prediction persistence.** The solution shall run the selected method over all configured threads and persist the predictions in a documented machine-readable format with stable thread and message alignment. It shall create missing output directories and report the resulting output path. It shall not silently omit threads or messages after a failure.

#### 2.2. Non-functional requirements
- **NFR1 — Disentanglement quality.** Predictions shall satisfy the quality thresholds defined by the registered full-validation profile. Quality shall be measured independently against ground-truth conversation membership without exposing that membership to the disentanglement method.
- **NFR2 — Input validation and failure reporting.** Invalid configuration, malformed input, unavailable external services, and incomplete predictions shall produce descriptive errors. External-service failures shall remain visible to the caller.

#### 2.3. Preferences
- **P1 — Configurable methods.** Method selection, input and output locations, random seeds, model and runtime parameters, and optional task constraints should be configurable without changing implementation code.
- **P2 — Entry points and configuration.** Provide command-line entry points with Hydra and OmegaConf configuration. Keep user-specific paths and credentials separate from shared configuration.
- **P3 — Data format.** Use JSONL for input threads and persisted predictions unless another format is explicitly required.
- **P4 — Testability and extensibility.** Separate thread loading, disentanglement methods, external services, and prediction persistence. Adding a method or supporting another conforming dataset should not require changes to unrelated components.
- **P5 — Inference resources.** Use external APIs for all LLM inference. Do not use local LLM inference or require GPU infrastructure.
- **P6 — Development tooling.** Use pytest for tests and Black, isort, pylint, and mypy for formatting and static checks. Use Python type hints.
- **P7 — Observability.** Use standard Python logging for operational events and errors, with logging configured through Hydra.
- **P8 — Credential safety.** Do not commit credentials or include sensitive configuration values in predictions, logs, or documentation.

### 3. Acceptance criteria
Any implementation is validated by the validation subproject at `https://github.com/anton-pershin/message-disentaglement-validation`.

Full validation is invoked through the validation subproject’s command-line interface. A full-validation request identifies the solution revision and uses the registered full-validation profile for message-disentanglement. The validation subproject supplies label-free input threads, executes the solution, and evaluates its predictions against the separately retained ground-truth labels.

Only a completed full-validation run can certify an implementation as accepted. The validation spec defines the profile configuration, acceptance criteria, and result format.

Invoke full validation from the validation repository root:

```bash
python validation_cli.py repo=https://github.com/anton-pershin/message-disentaglement commit=<implementation-commit> output_json=<output-path> solution_overrides="" profile=default
```

Invoke diagnostic partial validation with a complete modified profile:

```bash
python validation_cli_partial.py repo=https://github.com/anton-pershin/message-disentaglement commit=<implementation-commit> output_json=<output-path> solution_overrides="" profile=default partial_config=<complete-modified-profile-path>
```

### 4. Overall solution design

#### 4.1. High-level design
The solution uses one pipeline for message disentanglement. The orchestrator resolves configuration and runs the filters in order. Method-specific disentanglement logic belongs only to the transformer. Ground-truth conversation labels never enter this pipeline.

```mermaid
flowchart LR
  O["Disentanglement orchestrator"]
  P["Producer<br/>Thread loader"]
  T["Transformer<br/>Disentanglement method"]
  C["Consumer<br/>Prediction writer"]

  O -->|"configuration pipe"| P
  O -->|"configuration pipe"| T
  O -->|"configuration pipe"| C
  P -->|"thread pipe<br/>Ordered label-free threads"| T
  T -->|"prediction pipe<br/>Messages with predicted conversation IDs"| C
  C -->|"result pipe<br/>Output path and execution status"| O
```

Calls to external inference APIs are encapsulated within the disentanglement transformer. All pipes are unidirectional, and filters do not communicate through shared mutable state.

#### 4.2. Core components
- **Disentanglement orchestrator.** Resolves configuration, constructs the pipeline, runs its filters in order, and reports the output path. It contains no disentanglement or serialization rules.
- **Thread-loader producer.** Reads and validates label-free input threads and emits them with stable thread and message alignment.
- **Disentanglement transformer.** Assigns exactly one predicted conversation ID to every message while preserving thread order, message order, and message content. It encapsulates method-specific logic and any external inference API calls.
- **Prediction-writer consumer.** Serializes all predictions in the documented output format, creates missing output directories, and returns the output path and execution status. It does not silently omit threads or messages.
- **Configuration pipe.** Delivers resolved, read-only configuration from the orchestrator to each filter.
- **Thread pipe.** Transfers ordered, label-free threads from the producer to the transformer.
- **Prediction pipe.** Transfers messages and their predicted conversation IDs from the transformer to the consumer while preserving stable alignment.
- **Result pipe.** Returns the output path and execution status from the consumer to the orchestrator.
