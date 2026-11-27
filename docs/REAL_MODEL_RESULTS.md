# Real-model test results — 2026-11-27

First runs against real models, on the synthetic examples only. Anthropic (Claude Haiku 5.5,
Claude Sonnet 5.5) and OpenAI (gpt-4.1-mini, gpt-4o-mini, gpt-5.4-nano) through LiteLLM. (A
first OpenAI key was rejected with HTTP 401; a second worked.)

## Results

| Test | Result |
| ---- | ------ |
| Haiku, loan extraction, 30 docs | 99.6% field accuracy, 29/30 exact. One miss: `10/06/2035` read as 6 Oct (US order) instead of 10 June |
| Sonnet, loan extraction, 30 docs | 100% on every metric |
| Migrate Sonnet → Haiku (1 run per case) | PASS, no adaptation needed |
| Migrate Haiku → Sonnet | PASS, no adaptation needed |
| Migrate Sonnet → Haiku, 3 runs per case | First run: dev **PASS_WITH_WARNINGS** (Haiku's occasional date error), held-out PASS. Re-run: clean PASS (63/63) — the error is rare |
| Haiku with a near-empty prompt | Still 100% — the synthetic set is too easy to need adaptation |
| Sonnet as prompt optimiser | Produced a sound prompt from the failure clusters, kept `{{ schema_json }}`, and added day-first date guidance on its own |
| Haiku, native tool calling, 12 messages × 2 | 24/24 correct after the fixes below |

## What real models exposed, and what changed

1. **Model-specific parameters break portability.** Haiku 5.5 rejects `temperature: 0`
   ("only temperature=1 is supported"), so the profile that worked elsewhere errored on every
   call. Fixed in the profile. The adaptation loop's "temperature 0" step will error on such
   models; the loop discards it (the candidate gets worse) but it costs one iteration.
2. **"Pass with warnings" stopped the loop too early.** The loop only kept adapting on FAIL, so a
   probable regression was never worked on, and a lucky held-out split produced a plain PASS.
   Changed: the loop now keeps adapting until the dev gate is a clean PASS.
3. **Tool-call scoring was order-sensitive.** Claude called `escalate_to_human` before
   `route_ticket`; correct, but scored wrong. Changed: tool calls are compared as a set by
   default (`tool_call_order: exact` for workflows where order matters).
4. **The prompt and the ground truth disagreed.** Ground truth said escalated messages are high
   priority; the prompt never said so. Claude followed the prompt. Fixed the prompt. Evaluation
   finds specification gaps, not only model errors.
5. **Non-determinism needs repeats.** A model that cannot run at temperature 0 can pass one run
   and fail the next. Use `--repeats 3` (or more) for real gates.
6. **The test set must be hard enough.** Modern models ace the synthetic set even with a bare
   prompt, so it cannot separate models or exercise adaptation. A real deployment needs ground
   truth with real difficulty: scans, unusual clauses, ambiguous dates, missing fields.

## Simple vs complex set (2 runs per document)

| Set | Model | Field accuracy | Critical-field recall | Exact match |
| --- | ----- | -------------: | --------------------: | ----------: |
| Simple (30 docs, 3 styles) | Haiku 5.5 | 99.8% | 99.6% | 98.3% |
| Simple | Sonnet 5.5 | 100% | 100% | 100% |
| Complex (48 docs, 12 edge families) | Haiku 5.5 | 99.1% | 100% | 92.7% |
| Complex | Sonnet 5.5 | 99.0% | 100% | 91.7% |
| Complex, after the naming convention was written into the prompt | Haiku and Sonnet | 100% | 100% | 100% |

Every miss on the complex set was the same convention ("Demo Lending Co, New York branch" vs
"Demo Lending Co"); all 11 genuinely hard families were handled perfectly by both models. The
Sonnet → Haiku migration on the complex set then passed with no adaptation. See LEARNINGS L7–L8.

## OpenAI models on the complex set (2 runs per document)

| Model | Field accuracy | Critical-field recall | Exact match | Where it fails |
| ----- | -------------: | --------------------: | ----------: | -------------- |
| gpt-4.1-mini | 99.2% | 98.4% | 93.8% | basis points → null (6 of 8) |
| gpt-4o-mini | 99.7% | 99.5% | 97.9% | US month-first date read day-first |
| gpt-5.4-nano | 99.5% | 99.2% | 95.8% | basis points → base rate or null; kept "New York branch" |
| Claude Haiku / Sonnet | 100% | 100% | 100% | — |

All three GPT models scored 100% on the simple set's held-out cases.

## Cross-vendor migrations on the complex set (2 runs per case)

| Migration | What happened | Verdict |
| --------- | ------------- | ------- |
| Sonnet → gpt-4.1-mini (Sonnet as optimiser) | iter 0 FAIL (basis points); 2× prompt rewrite FAIL (fixed basis points, broke US dates); 1 worked example → dev PASS 100% | **PASS** |
| Sonnet → gpt-5.4-nano (Sonnet as optimiser) | iter 0 FAIL (US dates); temperature 0 → dev PASS; held-out still 91.7% exact | **PASS_WITH_WARNINGS** |
| gpt-4.1-mini → Haiku | quality equal (100%), token usage 1.88× vs a 1.5× limit; temperature-0 proposal rejected by the model, caught by the probe in 2 calls | **FAIL** (cost rule, see L13) |

See LEARNINGS L9–L14.

## Not yet tested

Ollama / small local models; real-world documents (long, tables, scans); tool calling on OpenAI;
cost in money rather than tokens; anything at volume.

## Reproduce

```bash
# .env (git-ignored) holds ANTHROPIC_API_KEY / OPENAI_API_KEY
set -a; . ./.env; set +a
E=examples/loan_terms
uv run llmport eval --task $E/task.yaml --profile $E/profiles/anthropic.yaml --ground-truth $E/ground_truth.jsonl
uv run llmport migrate --task $E/task.yaml --baseline $E/profiles/anthropic_sonnet.yaml \
  --target $E/profiles/anthropic.yaml --ground-truth $E/ground_truth.jsonl \
  --gate $E/gate.yaml --repeats 3 --out migrations/sonnet-to-haiku
```
