# Learnings and design considerations

What building and testing this framework taught us, and the rule each lesson turned into.
Newest at the bottom. Evidence for the real-model items: [REAL_MODEL_RESULTS.md](REAL_MODEL_RESULTS.md).

Each entry: **what happened** → **why it matters** → **what changed** → **rule going forward**.

---

## L1. Model-specific settings break portability

- **What happened:** the Anthropic profile set `temperature: 0`, which most models accept. Claude
  Haiku 5.5 rejects it ("only temperature=1 is supported"), so every call failed.
- **Why it matters:** "the same profile on another model" is not safe even for generation
  settings. A setting that is good practice on one model is an error on another.
- **What changed:** the profile for that model sets no temperature. The adaptation loop's
  "temperature 0" step will error on such models; the loop discards it (the candidate scores
  worse), at the cost of one iteration.
- **Rule:** model parameters belong to the profile, never to shared code or the task. Every new
  model gets a smoke run (`llmport eval --split holdout`) before a migration. *Considered next:*
  check a model's supported parameters before proposing a change.

## L2. "Pass with warnings" must not end adaptation

- **What happened:** with 3 runs per case, Haiku made an occasional date error on the dev split,
  so the dev gate said PASS_WITH_WARNINGS. The loop only adapted on FAIL, so it stopped without
  trying a fix; the smaller held-out split happened to be clean and the report said plain PASS.
- **Why it matters:** a probable regression was waved through by luck. In a regulated setting a
  clean-looking report that hides a known weakness is worse than a failing one.
- **What changed:** the loop keeps adapting until the dev gate is a clean PASS.
- **Rule:** warnings are work to do, not a pass. The dev history (with its warnings) is always
  part of the evidence report.

## L3. Tool calls must be scored as a set unless order matters

- **What happened:** Claude called `escalate_to_human` before `route_ticket`. Both calls were
  right, but the scorer compared calls by position and marked it wrong.
- **Why it matters:** a scorer that punishes correct behaviour makes a good model look worse and
  can block a valid migration — the evidence would be wrong, not the model.
- **What changed:** tool calls are compared regardless of order by default; a task sets
  `tool_call_order: exact` when sequence matters (multi-step workflows).
- **Rule:** before trusting a metric, check a sample of "failures" by hand. Scorers are code and
  get the same tests and review as the product.

## L4. Prompt and ground truth must say the same thing

- **What happened:** the ground truth expected escalated messages to be high priority; the prompt
  never said so. Claude followed the prompt and was scored wrong.
- **Why it matters:** evaluation finds specification gaps, not only model errors. If the rule
  lives only in the labeller's head, every model "fails" it and the comparison is meaningless.
- **What changed:** the rule was added to the prompt.
- **Rule:** every convention the ground truth relies on (units, date order, what counts as the
  lender, how to treat amendments) is written into the task prompt or schema description. When a
  strong model disagrees with ground truth, check the specification before blaming the model.

## L5. Models that cannot run deterministically need repeated runs

- **What happened:** Haiku (default temperature only) made the date error in one run and not in
  the next 63 attempts.
- **Why it matters:** one run per case can pass a model that fails sometimes, or fail one that
  usually passes.
- **Rule:** real gates use `--repeats 3` or more; the statistics already pair repeats by case.

## L6. The test set must be hard enough to separate models

- **What happened:** on the first synthetic set, Haiku scored 100% even with an almost empty
  prompt. The set could not tell models apart or give the adaptation loop anything to fix.
- **Why it matters:** a migration gate is only as strong as its ground truth. Easy data proves
  nothing about the cases that cause real incidents.
- **What changed:** a second, deliberately hard synthetic set built around real-world edge
  cases (`examples/loan_terms/ground_truth_complex.jsonl`, see L7 onwards).
- **Rule:** ground truth must include the hard cases by design — tagged as slices so their
  results are visible separately — and should grow from real production failures.

## L7. Frontier models handle the edge cases we can imagine; conventions are what break

- **What happened:** the complex set (48 documents, 12 edge-case families: OCR noise, US-format
  dates, dates relative to signing, amounts in words and shorthand, tranches, amendments,
  floating rates, basis points, a distractor governing law, a released guarantor, syndicate
  agents with distractor fees) dropped exact match from 98–100% to about 92% for both Claude
  Haiku and Sonnet. *Every* miss was one labelling convention: the document said "Demo Lending
  Co, New York branch", both models kept "New York branch", the ground truth did not. Every
  genuinely hard family was handled perfectly by both. With the convention written into the
  prompt, both scored 100% and a Sonnet → Haiku migration passed with no adaptation.
- **Why it matters:** this is the third time (after L4 and the tranche/amendment/agent rules
  written up-front) that the gap was the specification, not the model. Between two capable
  models the real migration risk is a silent change in *convention* — what a name includes,
  which date order, which amount — more than a loss of reading ability. Two models agreeing with
  each other and disagreeing with the ground truth is a strong signal of a specification gap.
- **What changed:** the prompt states that names are legal entity names without branch or role.
- **Rule:** keep a written list of conventions per task (in the prompt or schema descriptions)
  and treat it as part of the contract. When adding ground truth, write the convention down at
  the same time as the label. In triage, check "do both models agree?" first.

## L8. Hand-made edge cases are limited by the author's imagination

- **What happened:** the edge cases were ones we could think of and generate, and capable models
  solved all of them.
- **Why it matters:** the failures that matter in production are the ones nobody anticipated:
  long multi-page documents, tables, poor scans, conflicting clauses, unusual structures.
- **Rule:** ground truth for a real gate comes from real documents and from production failures
  promoted into the set, not only from synthetic templates. Migrations to much smaller models
  (local / SLMs) are where differences will show first, so test the framework there next.

## L9. Smaller models fail in model-specific places that the overall number hides

- **What happened:** on the complex set, three OpenAI models each failed a *different* critical
  field: gpt-4.1-mini returned null for "3.50% plus 125 basis points" (exact 93.8%), gpt-4o-mini
  read an explicitly month-first US date day-first (97.9%), gpt-5.4-nano returned only the base
  rate or null for basis points (95.8%). Claude Haiku and Sonnet had none of these. Overall field
  accuracy was 99%+ for all of them.
- **Why it matters:** an overall score would have approved every one of these migrations. Each
  model's weakness only shows in its slice.
- **Rule:** gate per slice, on critical fields, with zero tolerance where errors are costly;
  never sign off a migration on an overall number.

## L10. Prompt rules interact: a rule for one edge case can break another

- **What happened:** the rule "floating rate with no fixed rate → null", added for the
  floating-rate documents, is what made gpt-4.1-mini return null for basis-point rates (it read
  "base plus basis points" as floating). Claude applied the same rule correctly.
- **Why it matters:** prompt rules are not free; each one can change behaviour on other cases,
  differently on each model.
- **Rule:** after any prompt change, re-run the whole suite, every slice, on every model in use.

## L11. Prompt rewrites have side effects; targeted worked examples are safer

- **What happened:** in the real Sonnet → gpt-4.1-mini migration, Sonnet's rewritten prompt
  fixed basis points but broke US dates (the per-slice gate caught it and the change was
  dropped). The loop then retried the same rewrite from the same starting point and got the same
  result. One worked example of a basis-point document fixed the failure with no side effects:
  dev 100%, held-out PASS.
- **What changed:** the loop never runs the same strategy twice from the same starting profile.
- **Rule:** prefer the smallest targeted change (one example for one failure cluster) over a
  broad rewrite; broad rewrites are only safe behind a per-slice gate. *Considered next:* give
  the optimiser the regressions its previous attempt caused.

## L12. One passing iteration can be luck

- **What happened:** Sonnet → gpt-5.4-nano: setting temperature 0 turned the dev gate from FAIL
  to a clean PASS, but on held-out cases the candidate was still at 91.7% exact match, so the
  final verdict was PASS_WITH_WARNINGS (needs a human sign-off).
- **Why it matters:** with small slices and repeats=2, an improvement can be noise. The held-out
  split and the warning outcome did their job.
- **Rule:** treat a dev improvement as a hypothesis; the held-out result decides. For real gates
  use larger slices and more repeats, and never approve warnings without reading them.

## L13. Tokens are not comparable across vendors

- **What happened:** gpt-4.1-mini → Claude Haiku matched quality (100%) but failed the
  "tokens ≤ 1.5× baseline" check at 1.88×. Vendors count tokens differently, and structured
  output is wrapped differently (LiteLLM sends a tool definition to Claude on every call).
- **Why it matters:** a token-ratio limit is meaningful within one vendor, misleading across
  vendors. The question the business asks is cost in money and latency.
- **Rule / considered next:** replace the token ratio with cost per call using each profile's
  price per million input/output tokens; keep the token ratio only for same-vendor migrations.
  Not built yet.

## L14. A rejected setting should cost two calls, not a full run

- **What happened:** the "temperature 0" step on Claude Haiku failed every call of a full dev run
  (72 calls) before the loop discarded it.
- **What changed:** each proposal is first probed on 2 dev cases; if every call errors it is
  recorded as ERROR and skipped. Verified live: 2 calls instead of 72.
- **Rule:** cheap checks before expensive ones, everywhere in the loop.
