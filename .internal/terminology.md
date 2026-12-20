## Terminology

### General

| Term | Definition |
|------|------------|
| Dataset | A collection of interleaved message threads conforming to one documented input schema. |
| Interleaved message thread | An ordered sequence of messages from multiple source conversations, merged while preserving each source conversation's relative message order. |
| Source conversation | The original conversation to which a message belongs. |
| Artificial person ID | A label identifying a message's participant role. It does not necessarily identify the message's source conversation. |
| Ground-truth conversation membership | The correct mapping from each message to its source conversation, retained by the validation subproject and excluded from solution inputs. |
| Grouping hint | A non-empty list of zero-based message indices that must receive the same predicted conversation ID. It constrains the partition without supplying a conversation label. |
| Label-free input thread | An interleaved message thread containing message text and artificial person IDs, with optional grouping hints, without ground-truth conversation membership. |
| Predicted conversation ID | A solution-generated label identifying a predicted conversation within one thread. Equal IDs denote the same predicted conversation, but the ID strings need not match ground-truth labels. |
| Prediction | A thread's messages together with their predicted conversation IDs, preserving input thread order, message order, message content, and stable alignment. |
| Thread result | The fail-soft library outcome for one input position, containing its zero-based thread index and exactly one of a prediction or an expected per-thread execution error. |
| External inference API | A service outside the solution repository that performs LLM inference for a disentanglement method. |

### Pipeline components

| Term | Definition |
|------|------------|
| Filter | A pipeline component that produces, transforms, or consumes data. |
| Disentanglement orchestrator | The entry point that resolves configuration, constructs and runs the pipeline, and reports the output path without implementing disentanglement or serialization rules. |
| Thread-loader producer | The source filter that reads and validates label-free input threads and emits them with stable thread and message alignment. |
| Disentanglement transformer | The filter that assigns predicted conversation IDs and encapsulates method-specific logic and external inference API calls. |
| Prediction-writer consumer | The terminal filter that serializes predictions, creates missing output directories, and returns the output path and execution status. |

### Pipes

| Term | Definition |
|------|------------|
| Configuration pipe | A unidirectional connection that delivers resolved, read-only configuration from the orchestrator to a filter. |
| Thread pipe | A unidirectional connection that transfers ordered, label-free threads from the producer to the transformer. |
| Prediction pipe | A unidirectional connection that transfers predictions from the transformer to the consumer. |
| Result pipe | A unidirectional connection that returns the output path and execution status from the consumer to the orchestrator. |
