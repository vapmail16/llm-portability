# Architecture — LLM Portability / Model Auto-Migrator

Status: **v0.2 — phases 0–4 implemented** (2026-11-27). Companion to [../README.md](../README.md)
(the concept and walk-through). Where the implementation differs from the design below,
§13 says so. Lessons from building and testing it: [LEARNINGS.md](LEARNINGS.md).

This document describes *how* the framework is built: the components, the data they exchange,
the migration loop, and the decisions behind them.

---

## 1. Design principles

1. **The application never knows which model it is talking to.** It calls a *task*
   (`extract_loan_terms`), not a model (`gpt-x`). The model is configuration.
2. **Evidence over opinion.** No switch without an evidence report produced by the same eval
   suite that measured the baseline.
3. **Deterministic scoring first.** Field match, schema validity, tool-call correctness are
   scored by code. LLM-as-judge is used only where no deterministic scorer exists, and the judge
   itself is pinned and calibrated.
4. **Adapt the configuration, not the application.** Everything model-specific (prompt wording,
   few-shot examples, output-format hints, parameters) lives in a versioned *task profile*, so a
   migration produces a new profile, never a code change.
5. **Reversible.** Every switch is a config change with a one-step rollback.
6. **Vendor-neutral core.** Provider SDKs only appear inside adapters.

## 2. Core concepts

| Concept            | Meaning                                                                                       |
| ------------------ | --------------------------------------------------------------------------------------------- |
| **Task**           | A named unit of AI behaviour the app depends on (e.g. `extract_loan_terms`, `classify_doc`). Has an input schema, output schema, and optional tools. Model-independent. |
| **Task profile**   | How a task is run on a *specific model*: model id, prompt template, few-shot set, parameters, output strategy. Versioned and immutable once approved. |
| **Ground truth**   | Versioned set of cases for a task: input, expected output, critical fields, slice tags.       |
| **Eval suite**     | Ground truth + scorers + acceptance criteria for a task.                                      |
| **Baseline**       | The eval results of the currently approved profile. The bar a candidate must clear.            |
| **Candidate**      | A task profile for a new model under evaluation.                                              |
| **Evidence report**| The signed record of baseline vs candidate: metrics, deltas, failing cases, gate decision.    |

## 3. System overview

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         Business application(s)                           │
│               calls:  portability.run("extract_loan_terms", input)        │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼────────────────────────────────────────┐
│ RUNTIME PLANE — Portability layer                                         │
│   Task registry ─► Profile resolver ─► Prompt renderer ─► Model adapter   │
│                     (active profile,      (template +      (OpenAI /      │
│                      canary %, rollback)   few-shots)       Anthropic /   │
│                                                             Azure / SLM)  │
│   Output normaliser (schema validation, repair, tool-call mapping)        │
│   Telemetry (latency, tokens, cost, validation failures)                  │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │ reads approved profiles
┌──────────────────────────────────▼────────────────────────────────────────┐
│ CONTROL PLANE — Migration engine                                          │
│                                                                           │
│  Ground-truth store ─► Eval runner ─► Scorers ─► Regression analyser      │
│                            ▲                            │                 │
│                            │                            ▼                 │
│                     Adaptation engine ◄──── failure clusters              │
│                                                         │                 │
│                                              Gate ─► Evidence report      │
│                                                │                          │
│                                     Approval ─► Profile registry (switch) │
└───────────────────────────────────────────────────────────────────────────┘
```

Two planes, deliberately separated:

- **Runtime plane** — in the request path. Small, fast, boring. Only resolves a task to its
  approved profile and calls the model.
- **Control plane** — offline. Runs evals, adapts, decides. Never in the request path.

## 4. Runtime plane — the portability layer

### 4.1 Application-facing API

```python
result = portability.run(
    task="extract_loan_terms",
    input={"document_text": ...},
    context={"tenant": "...", "trace_id": "..."},
)
result.output  # validated against the task's output schema
result.profile_id  # which profile/model produced it (for audit)
result.usage  # tokens, latency, cost
```

The application depends only on the task's input/output schema.

### 4.2 Task registry

Declared in code or YAML, one per task:

```yaml
task: extract_loan_terms
input_schema: schemas/loan_doc_input.json
output_schema: schemas/loan_terms.json
critical_fields: [borrower_name, loan_amount, interest_rate, maturity_date]
tools: []                      # or tool definitions in a neutral format
```

### 4.3 Task profile

```yaml
profile_id: extract_loan_terms@claude-x@v3
task: extract_loan_terms
model: { provider: anthropic, id: <model-id>, params: { temperature: 0, max_tokens: 2000 } }
prompt:
  system: prompts/extract_loan_terms/system.v3.md
  user_template: prompts/extract_loan_terms/user.v3.md
few_shots: fewshots/extract_loan_terms/set-b.jsonl
output_strategy: native_json_schema   # | tool_call | prompted_json_with_repair
status: approved                       # draft | candidate | approved | retired
evidence_report: reports/2026-11-27-extract_loan_terms-v3.json
```

### 4.4 Model adapters

One adapter per provider family, implementing a single neutral interface:

```python
class ModelAdapter(Protocol):
    def generate(self, messages, *, output_schema=None, tools=None, params) -> NeutralResponse: ...
    def capabilities(self) -> Capabilities   # json_schema, tool_calls, max_context, vision, ...
```

Adapters translate:
- neutral messages ↔ provider message format
- neutral tool definitions ↔ provider tool/function format
- neutral output-schema request ↔ provider structured-output feature (or prompted fallback)
- provider errors ↔ neutral error types (rate limit, context overflow, refusal, safety block)

Candidate build-vs-buy: a thin wrapper over an existing multi-provider client (e.g. LiteLLM) is
acceptable for the transport layer; the task/profile model and output normaliser stay ours.

### 4.5 Output normaliser

Runs on every response, regardless of model:
1. Extract output (native JSON, tool-call arguments, or text block).
2. Validate against the task's output schema.
3. On failure: one bounded repair attempt (re-ask with the validation error), then fail typed.
4. Record validation outcome in telemetry — this is also a live regression signal.

### 4.6 Profile resolver and the hot-swap

- Each task has exactly one **active** approved profile, plus an optional **canary** profile
  with a traffic percentage.
- The switch is an atomic update of the task's active-profile pointer in the profile registry.
- Rollback = point back to the previous profile id (kept, never deleted).
- Resolver caches with a short TTL so a switch takes effect within seconds without redeploy.

## 5. Control plane — the migration engine

### 5.1 Ground-truth store

```json
{
  "case_id": "wl-000123",
  "task": "extract_loan_terms",
  "input": { "document_text": "..." },
  "expected": { "borrower_name": "...", "loan_amount": 2500000, "...": "..." },
  "critical_fields": ["loan_amount", "interest_rate"],
  "slices": ["doc_type:facility_agreement", "length:long", "scan_quality:low"],
  "source": "document-intelligence-pipeline@2026-11",
  "gt_version": "v4"
}
```

- Versioned as a whole (`gt_version`); every eval result records which version it used.
- **Slices** let the gate catch a regression hidden in an aggregate (e.g. fine overall, broken
  on scanned documents).
- Fed by the document-intelligence work, human-labelled cases, and promoted production failures.
- Split into **dev** (used by the adaptation engine) and **held-out** (used only by the gate) to
  stop the adaptation loop overfitting the test.

### 5.2 Eval runner

- Input: task profile + ground-truth version + split.
- Runs cases concurrently with rate limiting per provider; caches responses keyed by
  `(profile_id, case_id, gt_version)` so re-runs are cheap.
- Runs each case **N times** (configurable, e.g. 3) on non-deterministic models to measure
  variance, not just a single sample.
- Output: per-case raw outputs + per-case scores, stored as an immutable eval run.

### 5.3 Scorers

| Scorer                     | Type          | Measures                                                  |
| -------------------------- | ------------- | --------------------------------------------------------- |
| `schema_valid`             | deterministic | Output parses and validates against the output schema     |
| `field_exact` / `field_normalised` | deterministic | Per-field match (with normalisers for dates, amounts, names) |
| `critical_field_recall`    | deterministic | Critical fields present and correct                       |
| `hallucination`            | deterministic + judge | Values not supported by the input                 |
| `tool_call_correct`        | deterministic | Right tool, valid arguments, right order                  |
| `classification_match`     | deterministic | Label equality / confusion matrix                         |
| `semantic_equivalence`     | LLM judge     | Free-text answers equivalent to expected                  |
| `safety_refusal`           | deterministic + judge | Refuses what it should, answers what it should    |
| `cost`, `latency_p50/p95`  | measured      | Operational criteria                                      |

LLM-judge rules: fixed judge model and prompt, versioned; judge must be a different model from
the candidate; judge agreement with human labels measured on a calibration set before use.

### 5.4 Regression analyser

Compares candidate eval run vs baseline eval run on the same `gt_version`:

- Per metric, per slice: baseline, candidate, delta, confidence interval.
- Statistical test per metric (paired, since cases are shared — e.g. McNemar for pass/fail,
  bootstrap CI for rates) so small noise is not reported as regression.
- **Flip analysis**: cases that passed on baseline and fail on candidate (and vice versa).
- **Failure clustering**: groups failing cases by error signature (wrong field, schema error,
  missing tool call, refusal, truncated output…) — this is what the adaptation engine consumes.

### 5.5 Adaptation engine

Takes failure clusters on the **dev** split and proposes a new candidate profile. Adaptation
strategies, cheapest first:

1. **Parameter tuning** — temperature, max tokens, stop sequences.
2. **Output strategy switch** — native JSON schema ↔ tool call ↔ prompted JSON + repair, based on
   adapter capabilities.
3. **Prompt rewriting** — an optimiser LLM rewrites system/user prompts given the failure
   clusters and examples (DSPy/OPRO-style), constrained to keep the task semantics.
4. **Few-shot selection** — pick examples from the dev split that cover failing clusters.
5. **Decomposition** (later) — split one call into two for weaker models / SLMs.

Loop:

```
candidate_v0 = port(baseline_profile → target_model)      # straight carry-over
repeat up to K iterations or budget:
    run evals (dev split)
    if dev meets thresholds: break
    clusters = analyse(failures)
    candidate_{i+1} = adapt(candidate_i, clusters)
run evals (held-out split) → gate
```

Every iteration is recorded (profile diff + scores) so the evidence report shows *how* the
candidate was reached.

### 5.6 Gate

Acceptance criteria are declared per task, owned by the business owner of that task:

```yaml
task: extract_loan_terms
gate:
  must_not_regress:                  # candidate >= baseline - tolerance, statistically
    extraction_accuracy:   { tolerance: 0.2pp }
    critical_field_recall: { tolerance: 0.0pp }
    schema_valid:          { tolerance: 0.0pp }
  absolute_floor:
    critical_field_recall: 99.5%
    hallucination_rate:    { max: 0.15% }
  per_slice: true                    # apply the above to every slice with n >= 50
  operational:
    latency_p95_ms: { max: 4000 }
    cost_per_1k_cases: { max_ratio_to_baseline: 1.2 }
```

Gate outcomes: **PASS** (eligible to switch), **PASS WITH WARNINGS** (needs human sign-off),
**FAIL** (with the failing metrics/slices listed).

### 5.7 Evidence report

The artefact that makes "lossless" defendable. Contains:
- baseline and candidate profile ids, model ids, `gt_version`, scorer versions
- metric table (overall + per slice) with deltas and confidence intervals
- flip list and failure clusters with example cases
- adaptation history (what was changed and why)
- gate decision, approver, timestamp
- hash of the eval runs it is based on

Rendered as JSON (machine) + HTML/Markdown (human).

### 5.8 Approval and switch

```
gate PASS → approver signs off → profile status: approved
          → optional canary (x% traffic, live telemetry compared to baseline)
          → promote: active pointer = candidate
          → previous profile kept for rollback
```

## 6. End-to-end migration flow

```
1. Trigger        new model available / cost target / deprecation notice
2. Baseline       ensure a current baseline eval run exists for each task (held-out + dev)
3. Port           create candidate_v0 profile for target model
4. Evaluate       run dev split
5. Adapt loop     analyse → adapt → re-evaluate (bounded)
6. Verify         run held-out split once on the final candidate
7. Gate           apply acceptance criteria → evidence report
8. Approve        human sign-off (mandatory for warnings, configurable otherwise)
9. Canary         optional live shadow / percentage traffic
10. Switch        flip active profile; monitor live signals
11. Rollback      one-step, if live signals breach thresholds
```

For an app with many tasks the engine migrates **per task**: a model switch can be partial
(task A on Model B, task C still on Model A) until all tasks pass.

## 7. Data model (storage)

| Entity           | Key fields                                                                 |
| ---------------- | -------------------------------------------------------------------------- |
| `task`           | name, input_schema, output_schema, critical_fields, tools                  |
| `profile`        | profile_id, task, model, prompt refs, few_shots ref, params, output_strategy, status, parent_profile_id |
| `gt_case`        | case_id, task, input, expected, critical_fields, slices, split, gt_version |
| `eval_run`       | run_id, profile_id, gt_version, split, repeats, started_at, scorer_versions, hash |
| `case_result`    | run_id, case_id, attempt, raw_output, parsed_output, scores, latency, tokens |
| `comparison`     | baseline_run, candidate_run, metrics, slices, flips, clusters              |
| `gate_decision`  | comparison_id, criteria_version, outcome, approver, approved_at            |
| `active_profile` | task, profile_id, canary_profile_id, canary_pct, updated_at               |

PoC storage: Postgres (or SQLite) + files for prompts/few-shots under git. Raw outputs can go to
object storage once volume grows.

## 8. Technology choices (proposed for the PoC)

| Concern            | Choice                                   | Why                                      |
| ------------------ | ---------------------------------------- | ---------------------------------------- |
| Language           | Python 3.12, managed with uv             | Eval/ML ecosystem                        |
| Schemas            | Pydantic v2 + JSON Schema (MIT)          | One definition for validation + provider structured output |
| Provider transport | LiteLLM (MIT) behind our `ModelAdapter`  | 100+ providers today; our neutral contract stays ours, so LiteLLM is replaceable |
| Offline model      | `FakeAdapter` (ours)                     | Tests and demos with no API key or spend |
| Storage            | JSON/JSONL files → SQLite → Postgres     | Zero setup for PoC                       |
| Prompt templates   | Jinja2 (BSD)                             | Standard, sandboxable                    |
| Prompt optimisation| Own loop, DSPy (MIT) as an option        | Keep the loop inspectable                |
| Statistics         | SciPy (BSD)                              | Paired tests / bootstrap in Phase 1      |
| CLI                | Typer (MIT)                              | `eval`, later `compare`, `gate`, `switch`|
| Reports            | Jinja2 → HTML / Markdown                 | Shareable evidence                       |
| Tests              | pytest (MIT) with the fake adapter       | Deterministic CI without API spend       |

Not used: LangChain / LangGraph. LangChain's model abstraction overlaps LiteLLM with a heavier
dependency tree; LangGraph orchestrates agent workflows, which is not this problem. An app built
on either can still be migrated — the portability layer sits below it.

## 9. Security, governance and cost

- **Data residency**: ground truth may contain customer documents — each adapter declares where
  data goes; the gate refuses candidates on providers not approved for that task's data class.
- **Secrets**: provider keys via environment / vault, never in profiles.
- **Audit**: profiles, eval runs and gate decisions are append-only; the active pointer change is
  logged with approver.
- **Cost control**: response cache, per-migration budget cap, dev split sized smaller than
  held-out, repeats only on cases that disagree.
- **Model risk management**: the evidence report is designed to be the artefact a model-risk
  review consumes.

## 10. Known hard problems

| Problem                                   | Approach                                                               |
| ----------------------------------------- | ---------------------------------------------------------------------- |
| Non-determinism makes deltas noisy        | Repeats + paired statistical tests + tolerance bands                   |
| Adaptation overfits the eval set          | Dev / held-out split; held-out run once per candidate                  |
| LLM judge bias (favours its own family)   | Judge from a third family; calibrated against human labels            |
| Tool-calling and agentic flows            | Phase 2: trajectory-level ground truth (expected tool sequence + end state) |
| Capability gaps (context length, vision)  | Adapter `capabilities()` checked before porting; gate fails fast       |
| Ground truth drifts from production       | Promote production failures into GT; GT version on every result        |
| Long-context / cost blow-ups on SLMs      | Decomposition strategy; operational gate criteria                      |

## 11. Phasing

| Phase | Scope                                                                                     |
| ----- | ----------------------------------------------------------------------------------------- |
| **0 — Skeleton** ✅ | Task registry, 2 adapters, output normaliser, eval runner, deterministic scorers, CLI `eval` |
| **1 — Compare & gate** ✅ | Regression analyser (slices, stats, flips), gate config, evidence report        |
| **2 — Adapt** ✅ | Adaptation loop (params, output strategy, prompt rewrite, few-shots), dev/held-out split |
| **3 — Switch** ✅ | Profile registry with active pointer, rollback, canary, runtime `portability.run()` |
| **4 — Beyond** ◐ | Tool calling ✅, evidence dashboard ✅; agent trajectories, SLM decomposition — not built |

All phases are verified offline (rule-based stand-in models, 90 tests) and against real Claude and OpenAI models (see REAL_MODEL_RESULTS.md). The next real
milestone is one migration between two real models on a real-sized synthetic dataset.

## 12. Decisions log

| #  | Decision                                                      | Reason                                                   |
| -- | ------------------------------------------------------------- | -------------------------------------------------------- |
| D1 | Apps call tasks, not models                                    | Makes the model pure configuration                       |
| D2 | "Lossless" = no material regression vs agreed criteria          | Identical output across models is not achievable         |
| D3 | Runtime and control planes separated                           | Keeps the request path simple and reliable               |
| D4 | Deterministic scorers before LLM judges                        | Reproducible, auditable evidence                         |
| D5 | Dev / held-out ground-truth split                              | Prevents the adaptation loop gaming the gate             |
| D6 | Migrate per task, not per application                          | Partial migrations are safe and common                   |
| D7 | Separate initiative from the document-intelligence work; GT is the interface between them | Avoid coupling two architectures |

## 13. As built (v0.2)

How the implementation differs from, or pins down, the design above.

| Area | As built |
| ---- | -------- |
| Storage | Files, no database: run records and evidence as JSON, the registry as `state.json` (atomic replace) + `audit.jsonl`. One writer at a time. Postgres is the step for several writers. |
| Profiles | Few-shot examples live inside the profile (`prompt.few_shots`, each with its source case id). Adapted profiles are named `<target id>+a<iteration>` and record `parent_profile_id`. Profiles saved by `migrate` or the registry are self-contained (prompts inline). |
| Scoring | Nested outputs are flattened to paths (`tool_calls[0].arguments.queue`, `tool_calls[#count]`) and scored leaf by leaf, so tool calls use the same scorer as extraction. Hallucination = a value given where ground truth says "not stated" (null). No LLM judge yet. |
| Statistics | Pure Python: paired bootstrap over cases (1,000 samples by default, seeded) for 95% intervals; exact McNemar for pass/fail metrics. A regression *fails* only when the interval clears the tolerance; a point estimate beyond tolerance without that is a *warning* needing human sign-off. |
| Gate scope | Regression tolerances apply overall and per slice (slices under `min_slice_attempts` skipped); absolute bounds and operational limits apply overall. Cost is tokens per call, not currency. |
| Adaptation | Strategies in order: temperature 0 → output-strategy switch → optimiser prompt rewrite (only with `--optimiser`) → worked examples per failure cluster. Each proposal builds on the best candidate so far, so changes that do not help are dropped; a strategy is never re-run from the same starting profile, and each proposal is probed on 2 dev cases first (a proposal whose calls all error is recorded as ERROR and skipped). The loop stops at the first clean dev PASS (a warning keeps it adapting); the held-out split is evaluated once, on the final candidate. |
| Approval | Refused for FAIL evidence; PASS_WITH_WARNINGS needs `--allow-warnings`; evidence must be against the task's current active profile; the first profile of a task needs `--initial` and a note. Approval is written into the stored evidence report. |
| Runtime | Registry state cached for `cache_ttl_s` (5 s) so a promote/rollback applies without redeploy. Canary routing hashes a routing key (sticky per customer) or is random without one. Invalid output raises `OutputInvalidError` after one repair; a telemetry hook receives every result. |
| Tools | `Task.tools` (neutral JSON-schema function definitions) generates the output schema `{"tool_calls": [...]}`. Native tool calls via LiteLLM, or tool calls described in the prompt for models without native support. |
