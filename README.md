# LLM Portability — Evaluation-Driven Model Auto-Migrator

> **Enterprise LLM Portability:** an evaluation-driven capability that enables AI applications
> to migrate between models while demonstrating no material loss against defined business
> ground truth.

Status: **Phases 0–4 built** (2026-11-27). Verified offline (88 tests) and against real Claude
models (Haiku 5.5, Sonnet 5.5): see [docs/REAL_MODEL_RESULTS.md](docs/REAL_MODEL_RESULTS.md).
Lessons and the design rules they produced: [docs/LEARNINGS.md](docs/LEARNINGS.md).
OpenAI not yet tested.
The ask in one line:

> An auto-migrator from any LLM to any LLM, given a set of evals and ground truth — hot-swap any
> model without material loss.

**Data rule:** this repository uses synthetic or public data only.

---

## 1. The problem

**Applications live longer than models do.** The model ecosystem changes every few months, but
an enterprise AI application is usually hard-wired to whichever LLM was approved when it was
built.

When the organisation needs to move from Model A to Model B — for cost, performance, risk,
hosting, decommissioning, or because a better model appeared — someone has to work out by hand:

- Does the new model behave equivalently?
- Which prompts need changing?
- Are structured outputs still identical / schema-valid?
- Do tool calls still work?
- Has accuracy fallen?
- Are safety / guardrail behaviours preserved?
- Can we prove all of this against the original application's ground truth?

Today that is slow, manual, and undocumented — so migrations either don't happen or happen
without evidence.

## 2. What we are building

A framework that takes:

```
Existing AI application + Current LLM + Ground Truth + Eval Suite
```

and automatically:

1. **Tests** candidate models against the eval suite
2. **Identifies** behavioural differences vs the current model
3. **Adapts** prompts / configuration / model-specific components for the candidate
4. **Re-runs** evaluations
5. **Proves** that required quality thresholds are maintained
6. **Switches** the underlying model — without rebuilding the application

```
Model A → evaluate B → adapt → regression test → approve → hot-swap to B
```

The end state: **model-agnostic AI applications with evidence-based automated migration.**

## 3. Defining "lossless"

We cannot promise token-for-token identical behaviour between probabilistic models. The
defendable claim is:

> **Lossless against defined business acceptance criteria** — no material regression against
> the agreed evaluation suite.

Example — ground truth of 10,000 loan-document extraction cases. Current model baseline:

| Metric                      | Baseline |
| --------------------------- | -------- |
| Extraction accuracy         | 98.7%    |
| Critical-field recall       | 99.5%    |
| Structured-output validity  | 99.9%    |
| Hallucination rate          | 0.15%    |

A candidate must meet or exceed the agreed thresholds (per metric, per critical slice) before it
is allowed to replace the current model.

## 4. Target architecture (first cut)

Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```
Business Application
        │
Model portability layer        ← one interface; app never calls a vendor SDK directly
        │
Evaluation + ground-truth framework
        │
Model A | Model B | Model C | SLM
```

Main components:

| Component                 | Responsibility                                                                 |
| ------------------------- | ------------------------------------------------------------------------------ |
| **Portability layer**     | Vendor-neutral call interface (chat, structured output, tool calls); per-model adapters and prompt variants; routing/config switch for the hot-swap |
| **Ground-truth store**    | Versioned test cases: inputs, expected outputs, critical fields, slices        |
| **Eval runner**           | Runs a model+config against the suite; deterministic scorers (exact/field match, schema validity, tool-call correctness) plus LLM-judge scorers where needed |
| **Diff / regression analysis** | Per-metric, per-slice comparison vs baseline; surfaces *which* cases broke and why |
| **Adaptation engine**     | Proposes prompt/config changes for the candidate (prompt rewriting, few-shot selection, output-format fixes), loops back into the eval runner |
| **Gate + switch**         | Applies acceptance thresholds, records the evidence report, flips the model in config (with rollback) |

## 5. Relationship to the document-intelligence work

Kept as **two distinct initiatives** — don't force the migrator into the semantic-layer
architecture. But they connect:

```
Documents → context → semantic representation → validated data
        produces
Ground Truth + Business Semantics + Benchmark cases
        which feed
LLM → Migration Engine → Candidate LLM → Evaluation → Regression Analysis → Switch
```

The document work is a natural **source of high-quality ground truth** for this framework.

## 5a. Open-source stack

Built only on permissively licensed open-source libraries, so it can be reviewed and adopted
anywhere: **LiteLLM** (MIT — one call interface for 100+ providers, incl. Azure OpenAI, Bedrock,
Vertex, Ollama), **Pydantic** (MIT — schemas and validation), **Typer** (MIT — CLI), **PyYAML**
(MIT), **Jinja2** (BSD — prompt templates and reports), **jsonschema** (MIT), **pytest** (MIT),
**ruff** (MIT, dev). The statistics (bootstrap intervals, exact McNemar) are plain Python, so no
SciPy. DSPy (MIT) remains an option for a stronger prompt optimiser later.

## 6. What is built

| Phase | What it does | Where |
| ----- | ------------ | ----- |
| **0 — Measure** | Tasks, profiles, LiteLLM + offline adapters, output validation with one repair, field-level scoring, per-slice metrics, run records | `tasks` `profiles` `adapters/` `normaliser` `scorers` `runner` · `llmport eval` |
| **1 — Compare & gate** | Paired comparison of two runs (bootstrap 95% intervals, exact McNemar), case flips, failure clusters, business-owned gate (regression tolerances, hard bounds, latency, tokens), evidence report in JSON / Markdown / HTML | `compare` `gate` `evidence` · `llmport gate` |
| **2 — Adapt** | Dev/held-out split; loop tries strategies cheapest first (temperature, output strategy, optimiser prompt rewrite, worked examples), keeps only changes that help, proves the result once on held-out cases | `adapt` · `llmport migrate` |
| **3 — Switch** | File-based registry: immutable profiles, approval only with passing evidence against the *current* active profile, partial rollout by routing key, promote, one-step rollback, audit log; runtime `Portability.run()` the app calls | `registry` `runtime` · `llmport registry …`, `llmport run` |
| **4 — Beyond** | Tool-calling tasks (native or prompted), nested-output scoring, dashboard of all evidence reports | `tasks.ToolSpec` · `examples/support_routing` · `llmport dashboard` |

**Not built yet:** splitting one call into several for small models, multi-step agent
trajectories, live shadow traffic, cost in currency (tokens only), a database-backed
registry for several writers, cost in money (the gate compares tokens, which is misleading
across vendors — see LEARNINGS L13). **Verified with real models:** extraction on both sets,
same-vendor and cross-vendor migrations (including one that needed adaptation to pass), the
prompt optimiser, tool calling on Claude. **Not yet:** Ollama / local models, real documents.

## 7. Open questions

- Who owns the acceptance thresholds — per application, per business line?
- How much ground truth is enough, and how is it kept current?
- Where are LLM-as-judge scores acceptable vs deterministic scoring only?
- How do we handle tool-calling and agentic flows, not just single-call tasks?
- Cost/latency as gate criteria alongside quality?
- Governance: who approves the switch, and what audit trail does the evidence report need?

## 8. Walk-through (offline, no API key)

```bash
uv sync
uv run pytest                      # 90 tests
E=examples/loan_terms
```

The example is 30 made-up loan documents in three styles (formal agreement, offer letter, term
sheet); 9 are held out. A harder set, `ground_truth_complex.jsonl` (48 documents, 12 edge-case
families such as OCR noise, US dates, amendments, floating rates and tranches), works with every
command in place of `ground_truth.jsonl`. Three rule-based stand-in "models" play the parts
(`examples/loan_terms/fake_models.py`): **careful** is the current approved model, **fewshot**
is a new model that is weak on offer letters until its prompt contains a worked example of
one, **regex** is weak on letters and never improves.

**1. Measure a model.**

```bash
uv run llmport eval --task $E/task.yaml --profile $E/profiles/fake.yaml --ground-truth $E/ground_truth.jsonl
```

**2. Migrate to a new model.** Adapts on the 21 dev cases, then proves the result on the 9
held-out cases and writes the evidence report:

```bash
uv run llmport migrate --task $E/task.yaml --baseline $E/profiles/fake_careful.yaml \
  --target $E/profiles/fake_fewshot.yaml --ground-truth $E/ground_truth.jsonl \
  --gate $E/gate.yaml --out migrations
```

Expected: iterations 0–2 fail the dev gate (temperature and output strategy don't help), the
worked-example step passes, the held-out gate passes. Open the `.html` under
`migrations/reports/`.

**3. Approve and switch.**

```bash
uv run llmport registry register --profile $E/profiles/fake_careful.yaml
uv run llmport registry approve extract_loan_terms@fake-careful@v1 --by "Owner" --initial --note "current production model"
uv run llmport registry promote extract_loan_terms extract_loan_terms@fake-careful@v1
uv run llmport registry register --profile migrations/profiles/<id>.yaml --evidence migrations/reports/<id>.json
uv run llmport registry approve 'extract_loan_terms@fake-fewshot@v1+a3' --by "Model Risk"
uv run llmport registry canary extract_loan_terms 'extract_loan_terms@fake-fewshot@v1+a3' --pct 10
uv run llmport registry promote extract_loan_terms 'extract_loan_terms@fake-fewshot@v1+a3'
uv run llmport registry rollback extract_loan_terms   # one step back
uv run llmport registry status
```

**4. Call it like an application would.**

```bash
uv run llmport run --task $E/task.yaml --input '{"document_text": "TERM SHEET\nBorrower: ..."}'
```

or in code:

```python
from llmport.registry import Registry
from llmport.runtime import Portability
from llmport.tasks import load_task

port = Portability(Registry("registry"), [load_task("examples/loan_terms/task.yaml")])
result = port.run("extract_loan_terms", {"document_text": text}, routing_key=customer_id)
result.output, result.profile_id
```

**Other commands:** `llmport gate` compares two saved runs; `llmport dashboard --reports
migrations/reports` builds an index of all evidence reports. Tool calling:
`uv run llmport eval --task examples/support_routing/task.yaml --profile
examples/support_routing/profiles/fake.yaml --ground-truth
examples/support_routing/ground_truth.jsonl`.

**With real models:** put keys in a git-ignored `.env` (`OPENAI_API_KEY=...`,
`ANTHROPIC_API_KEY=...`), load it with `set -a; . ./.env; set +a`, and use the `openai.yaml` /
`anthropic.yaml` / `anthropic_sonnet.yaml` / `ollama.yaml` profiles as `--baseline` / `--target`
(set a model id your account can use). Use `--repeats 3` or more for real gates: models that
cannot run at temperature 0 vary between runs. Add `--optimiser <profile>` to `migrate` to let a model
rewrite prompts; that model sees dev-split ground-truth values, so it must be approved for that
data.

## 9. Folder layout

```
llm-portability/
├── README.md, docs/ARCHITECTURE.md
├── src/llmport/
│   ├── tasks.py          task definitions: output schema or tools, critical fields
│   ├── profiles.py       task profiles: model, prompt, worked examples, params
│   ├── adapters/         LiteLLM (any provider) + fake (offline)
│   ├── normaliser.py     parse, validate, one repair; native or prompted tool calls
│   ├── ground_truth.py   versioned cases with slices and dev/holdout split
│   ├── scorers.py        deterministic field-level scoring (nested outputs too)
│   ├── runner.py         run a profile over ground truth; save / load run records
│   ├── compare.py        paired comparison, intervals, flips, failure clusters
│   ├── gate.py           acceptance criteria and the gate decision
│   ├── evidence.py       evidence report (+ templates/)
│   ├── adapt.py          adaptation strategies and the migrate loop
│   ├── registry.py       approve / canary / promote / rollback, audit log
│   ├── runtime.py        Portability.run(): what the application calls
│   ├── dashboard.py      index of evidence reports
│   └── cli.py            `llmport ...`
├── examples/loan_terms        extraction: 30 synthetic documents, gate, 6 profiles
├── examples/support_routing   tool calling: 12 synthetic messages
└── tests/
```
