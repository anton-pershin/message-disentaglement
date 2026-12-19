# Improve disentanglement quality

**Status**: active — accepted implementation validated; awaiting integration into `main`

## Objective

Improve the implementation so that AC4 and AC5 become accepted in the registered `default` full-validation profile. Keep every other acceptance criterion accepted. See [issue #3](https://github.com/anton-pershin/message-disentaglement/issues/3) and the [constitution](../constitution-spec.md).

## Current constraints

- Do not change the constitution, the validation spec, or the registered `default` profile thresholds.
- Give the disentanglement method only label-free message text, message order, and artificial person IDs. Never give it ground-truth conversation membership.
- Preserve complete predictions and exact input alignment. Keep AC1, AC2, AC3, and AC6 accepted.
- Use an external inference API for LLM inference. Do not use local LLM inference or GPUs.
- Keep the method and its configuration independent of dataset identity. Expose task constraints through configuration.
- Keep credentials outside shared configuration, predictions, logs, and documentation.
- The validator gives the solution only `PATH`, `LANG`, `LC_ALL`, `LC_CTYPE`, and `TZ` from its environment. The normal solution run cannot inherit `CAILA_API_KEY` or proxy variables.
- The validator has a 600-second timeout for each solution execution.
- The unavailable-external-API scenario must fail promptly and clearly, without prediction output.

## Current state

The only integrated implementation is the Spec 01 constant-conversation baseline. It assigns every message in a thread to `conversation_0`.

Full-validation run `20261218T164749280687Z_9be0c7e66c814843bc6ceb9121010b16` used solution commit `e7120623feb626996c8af2a8b3cb5f81b05ec716`. Its run directory is `/home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261218T164749280687Z_9be0c7e66c814843bc6ceb9121010b16`.

- VM6: `0.4061638749`.
- VM7: `1.0`.
- VM8: `0.5725217959`; AC4 is valid but not accepted.
- VM9: `0.0`; AC5 is valid but not accepted.
- AC1, AC2, AC3, and AC6 are accepted.

The registered dataset has 1,417 threads and 44,678 messages. There are 698 two-conversation threads and 719 three-conversation threads. Each source conversation has at least 10 messages. These are generation constraints, not labels available to the solution.

The best diagnostic candidate uses one `gpt-6-luna` request per thread. It asks for a complete JSON partition and uses semantic, sequential, speaker-turn, and configurable generation constraints. Low reasoning effort and a maximum of 32 concurrent API requests gave VM8 `0.9665680593` and VM9 `0.7725` across 400 sampled threads after one correction retry for invalid output. These are direct local diagnostics. They are not full-validation or partial-validation results and do not certify acceptance.

The numerical evidence is in [the experiment summary](evidence/improve-disentanglement-quality-summary.json).

Full-validation run `20261219T084139860380Z_d7ea7b358446456bbc8d82cd29ddab37` accepted the Spec 03 implementation at commit `9ab6c4a2b2bc72ce5d5c23c486f3e705d62a2d4c`. Every project criterion is accepted. VM8 is `0.9640491352`, and VM9 is `0.7529992943`. The run directory is `/home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261219T084139860380Z_d7ea7b358446456bbc8d82cd29ddab37`. This satisfies the investigation objective for that implementation. Project completion still requires integration into `main`.

## Contexts

| ID | Solution implementation | Validation setup | Runtime and environment | Baseline |
|----|-------------------------|------------------|-------------------------|----------|
| C1 | Spec 01 baseline, commit `e7120623...` | Full validation, registered `default` profile, all 1,417 threads | Validator Python 3.12; no external inference | Run `20261218T164749280687Z_9be0c7e66c814843bc6ceb9121010b16` |
| C2 | Uncommitted diagnostic prompt; no solution code change | First 30 label-free threads retained in C1; local scoring only | `gpt-6-luna`, default reasoning, temperature 0, maximum 4 concurrent API requests | C1 metrics |
| C3 | Uncommitted diagnostic prompt; no solution code change | Seeded 100-thread sample from indices 30–1416; local scoring only | `gpt-6-luna`, default reasoning, temperature 0, maximum 32 concurrent API requests | C1 metrics |
| C4 | Same prompt and sample as C3 | Same as C3 | Same as C3 but maximum 64 concurrent API requests | C3 |
| C5 | Same prompt and sample as C3 | Same as C3 | `gpt-6-luna`, low reasoning, temperature 0, maximum 32 concurrent API requests | C3 |
| C6 | C5 prompt plus the configurable minimum of 10 messages per source conversation | Same as C3 | Same as C5 | C5 |
| C7 | Same prompt as C6 | Seeded 300-thread sample disjoint from C2–C6; local scoring only | Same as C5 | C6 |
| C8 | Spec 03 implementation candidate in the pre-push workspace | First 30 label-free threads retained in C1; local scoring only | Actual CLI, `httpx`, `gpt-6-luna`, low reasoning, 32 concurrent API requests | C1 and C6 |
| C9 | Spec 03 implementation, commit `1832ead7...` | Official partial validation, first 100 threads, run `20261219T083021868748Z_4cabb50f97974150b4a2a8f1d9531c30` | Validator-managed isolated venv and exact pushed commit | C8 |
| C10 | Same implementation as C9 | Official full validation, all 1,417 threads, run `20261219T083133705786Z_35b1fed23a4c40c99da96c6b87846700` | Same as C9; one correction retry | C9 |
| C11 | Spec 03 implementation, commit `9ab6c4a...`, with three correction attempts | Official full validation, all 1,417 threads, run `20261219T084139860380Z_d7ea7b358446456bbc8d82cd29ddab37` | Validator-managed isolated venv and exact pushed commit | C10 |

## Current understanding

### Supported by evidence

- The constant baseline merges every source conversation. This produces perfect pairwise recall and low pairwise precision. It cannot recover any multi-conversation thread exactly.
- Whole-thread semantic partitioning is a viable candidate. In C6 and C7 combined, 400 of 400 threads had valid partitions after at most one correction retry.
- In C6 and C7 combined, macro pairwise precision was `0.9677583822`, macro pairwise recall was `0.9675505570`, and macro pairwise F1 was `0.9665680593`.
- In C6 and C7 combined, 309 of 400 partitions were exact. VM9 was `0.7725`. The 95 percent Wilson interval for this sample proportion is approximately `[0.7289, 0.8109]`.
- Output validation and retry are required. In C6 and C7, 18 of 400 first responses omitted one or more message indices. All 18 had valid output after one correction retry.
- A valid response is not necessarily an exact response. In C6 and C7, 18 threads had F1 below `0.80`, and 17 had the wrong number of predicted conversations.
- Low reasoning reduced runtime. C3 projected about 583 seconds for 1,417 threads with default reasoning. C5 projected about 273 seconds with low reasoning on the same sample.
- More concurrency did not improve throughput. C4 allowed 64 concurrent API requests and was slower than C3 with a limit of 32. C4 projected about 1,096 seconds for the full population.
- Repeated requests with temperature 0 produced different partitions. The API must be treated as non-deterministic.
- The API and `gpt-6-luna` are available through the supplied CAILA endpoint. A models request also succeeded with the validator's minimal environment, with the key read from the user credential file and without inherited proxy variables.
- The implemented CLI candidate completed the 30-thread prefix with VM8 `0.9493795832` and VM9 `0.7333333333`. All input text and person IDs remained aligned.
- Official partial validation on 100 threads accepted every project criterion, with VM8 `0.9499395277` and VM9 `0.71`.
- The first official full run did not produce predictions. One thread remained incomplete after one correction retry, so quality metrics could not be computed. One correction attempt is not reliable enough for the full population.
- After the retry policy was increased to three attempts, the second official full run accepted every project criterion. VM6 was `0.9658355264`, VM7 `0.9640644675`, VM8 `0.9640491352`, and VM9 `0.7529992943`. The run completed in about 4 minutes 12 seconds, within the 600-second limit.
- The user credential file remains resolvable when `HOME` is absent because Python resolves the system home directory. No credential value was recorded in the evidence.

### Tentative or unresolved

- The accepted full result applies only to solution commit `9ab6c4a2b2bc72ce5d5c23c486f3e705d62a2d4c`. Any later solution-code change needs a new full run.
- Adding the 10-message constraint coincided with an exact-rate increase from `0.71` to `0.76` on the repeated 100-thread sample. API variation prevents a firm causal conclusion from that comparison alone.
- A limit of 32 concurrent API requests is the best tested setting, but full-population throughput and provider rate limits can differ from the samples.
- One correction retry was sufficient in the 400-thread diagnostic experiments, but not in the first 1,417-thread full run. The implementation needs a bounded policy for repeated invalid output, API errors, rate limits, and timeouts.
- Reading the key from the user file works in the current environment. The implementation must keep this mechanism configurable and must not expose the key.
- The best repair strategy is unresolved. The first correction-retry probe made output valid but had per-thread F1 `0.7492`. A fresh retry or a constrained repair may be better for some failures.

## Experiments and decisions

| ID | Idea or question | Context | Result and evidence links | Decision and rationale |
|----|------------------|---------|---------------------------|------------------------|
| E1 | What causes the baseline gap? | C1 | Constant assignment gives VM6 `0.4062`, VM7 `1.0`, VM8 `0.5725`, and VM9 `0.0`. [Baseline run result](file:///home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261218T164749280687Z_9be0c7e66c814843bc6ceb9121010b16/result.json) | Replace constant assignment. Tuning the baseline cannot separate conversations. |
| E2 | Can one LLM request partition a complete thread? | C2 | The first probe recovered thread 0 exactly. | Test a larger deterministic prefix. |
| E3 | Does the prompt work on 30 threads? | C2 | Twenty-nine responses were valid. VM8 over valid responses was `0.9722885607`. Exact recovery over all 30 was `0.7666666667`. [Summary](evidence/improve-disentanglement-quality-summary.json) | Continue with the candidate. Add output validation and retry. |
| E4 | Can correction feedback repair an omitted index without ground truth? | C2 | Thread 27 omitted index 43. The retry returned a complete partition, but its F1 was `0.7492260062` and it was not exact. | Use retry for completeness, but do not assume that repair improves semantic quality. |
| E5 | Does default reasoning scale to a new 100-thread sample? | C3 | After retry, all 100 were valid. VM8 was `0.9786852352`; VM9 was `0.80`. Estimated full-population API time was 583 seconds. [Summary](evidence/improve-disentanglement-quality-summary.json) | Quality is promising, but runtime has too little margin under the 600-second timeout. |
| E6 | Does a limit of 64 concurrent API requests improve throughput? | C4 | All 100 were valid after retry. VM8 was `0.9849923197`; VM9 was `0.86`. Runtime increased to 77 seconds from 41 seconds in C3. | Do not use a limit of 64. Keep 32 as the current candidate. |
| E7 | Can low reasoning reduce runtime while passing the diagnostic targets? | C5 | All 100 were valid after retry. VM8 was `0.9623500811`; VM9 was `0.71`. Estimated full-population API time was 273 seconds. [Summary](evidence/improve-disentanglement-quality-summary.json) | Prefer low reasoning for the next candidate. |
| E8 | Does the registered 10-message minimum help as a task constraint? | C6 | All 100 were valid after retry. VM8 was `0.9693252140`; VM9 was `0.76`. Estimated full-population API time was 275 seconds. | Include the minimum as a configurable prompt constraint and test a disjoint sample. |
| E9 | Does the candidate generalize to 300 disjoint threads? | C7 | First-pass valid output: 286 of 300. After retry: 300 of 300. VM8 was `0.9656490077`; VM9 was `0.7766666667`. Estimated full-population API time was 233 seconds. [Summary](evidence/improve-disentanglement-quality-summary.json) | Select this candidate for an implementation spec after approval. Do not claim acceptance yet. |
| E10 | Can the solution reach the API under validator environment restrictions? | Local environment check | The credential file was resolvable without `HOME`. A models request succeeded with only the minimal environment. [Summary](evidence/improve-disentanglement-quality-summary.json) | Use a configurable credential-file mechanism and explicit failure handling. Test the real validator path after implementation. |
| E11 | Does the implemented CLI reproduce the diagnostic quality? | C8 | The actual CLI produced valid output for all 30 threads. VM6 was `0.9502530283`, VM7 `0.9514448388`, VM8 `0.9493795832`, and VM9 `0.7333333333`. [Summary](evidence/improve-disentanglement-quality-summary.json) | Commit the candidate and test an exact pushed revision through the validation service. |
| E12 | Does the exact pushed revision pass validator-managed partial execution? | C9 | Run `20261219T083021868748Z_4cabb50f97974150b4a2a8f1d9531c30` accepted AC1–AC6. VM8 was `0.9499395277` and VM9 `0.71`. Run directory: `/home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261219T083021868748Z_4cabb50f97974150b4a2a8f1d9531c30`. | Proceed to full validation on the same commit. |
| E13 | Does the same revision complete full validation? | C10 | Run `20261219T083133705786Z_35b1fed23a4c40c99da96c6b87846700` completed with invalid AC1, AC2, AC4, and AC5. One thread omitted index 5 after the only correction retry, so no prediction file was written. AC6 remained accepted. Run directory: `/home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261219T083133705786Z_35b1fed23a4c40c99da96c6b87846700`. | Retain the negative result. Increase the default to three bounded correction attempts and include thread indices in execution errors. |
| E14 | Does three-attempt correction produce an accepted full implementation? | C11 | Run `20261219T084139860380Z_d7ea7b358446456bbc8d82cd29ddab37` accepted AC1–AC6. VM8 was `0.9640491352`, VM9 `0.7529992943`, and the run took about 252 seconds. Run directory: `/home/tony/reps/github/anton-pershin/message-disentaglement-validation/runs/20261219T084139860380Z_d7ea7b358446456bbc8d82cd29ddab37`. | The objective is achieved for commit `9ab6c4a...`. Open the implementation PR for review. Project completion waits for integration into `main`. |

## Next candidates

- [x] Create [03 LLM disentanglement](../specs/03-llm-disentanglement-general-spec.md) for a configurable external-LLM disentanglement transformer.
- [x] Implement the approved candidate with `gpt-6-luna`, low reasoning, a maximum of 32 concurrent API requests, bounded correction retries (default three after E13), and configurable constraints for two or three conversations and at least 10 messages per conversation.
- [ ] Require strict response validation: unique conversation IDs, valid zero-based indices, and exactly one assignment for every input message. Never fill missing assignments silently.
- [ ] Preserve prediction order and alignment. On final failure, return a non-zero status and remove incomplete output.
- [ ] Add tests with a mock API for valid output, malformed JSON, missing and duplicate indices, retry behavior, rate limits, timeouts, unavailable service, credential failure, and incomplete output cleanup.
- [ ] Use a real HTTP client dependency that the validator recognizes as external API use. Honor the unavailable-API test signal and environment base-URL override. Fail before prediction output in that scenario.
- [x] Run partial validation on a pushed implementation for diagnostic feedback. Then run full validation on the unchanged `default` profile and record the runs in `.internal/validation-results.md` and this investigation.
- [ ] If VM9 remains below target, test a second independent semantic pass or a constrained repair pass. Do not select repairs with ground-truth labels.
- [ ] If runtime approaches the limit, test bounded changes to the concurrency limit and request timeout. Do not assume that more concurrent requests improve throughput.

## Linked specs

- [01 Baseline solution](../specs/01-baseline-solution-general-spec.md): supplies the integrated pipeline and the baseline behavior to replace.
- [03 LLM disentanglement](../specs/03-llm-disentanglement-general-spec.md): specifies the selected external-LLM candidate and requires accepted full validation.
