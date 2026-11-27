"""The migration engine: port a task to a new model, adapt it until it clears the gate on the
dev split, then prove it once on the held-out split.

Loop (cheapest strategies first, every step recorded for the evidence report):

    candidate_v0 = target profile as given
    repeat up to max_iterations:
        eval dev split -> compare with baseline -> gate
        stop at a clean PASS (warnings keep the loop adapting)
        cluster the failures -> next applicable strategy proposes a new profile
        (never the same strategy twice from the same starting profile)
        probe the proposal on a few cases; skip it if every call errors
    final = best candidate seen
    eval held-out split (baseline and final) -> gate -> evidence report

The adaptation loop never sees held-out cases, so it cannot overfit the test it is judged on.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from llmport.adapters import ModelAdapter, build_adapter
from llmport.adapters.base import Message
from llmport.compare import FailureCluster, compare, failure_clusters
from llmport.evidence import EvidenceReport, build_evidence
from llmport.gate import GateConfig, GateDecision, evaluate_gate
from llmport.ground_truth import GroundTruth
from llmport.profiles import FewShot, Profile
from llmport.runner import EvalRun, run_eval
from llmport.tasks import Task

AdapterFactory = Callable[[Profile], ModelAdapter]


@dataclass
class AdaptContext:
    task: Task
    profile: Profile  # the profile to improve (best so far)
    run: EvalRun  # its dev-split run
    clusters: list[FailureCluster]
    dev: GroundTruth
    decision: GateDecision
    iteration: int  # the iteration the proposal will be evaluated in


@dataclass
class Proposal:
    profile: Profile
    strategy: str
    changes: str


class Strategy(Protocol):
    name: str
    max_uses: int

    def propose(self, ctx: AdaptContext) -> Proposal | None: ...


def derive(ctx: AdaptContext, root_id: str, **updates: Any) -> Profile:
    """A new candidate profile: a copy of the current best with `updates` applied."""
    return ctx.profile.model_copy(
        update={
            **updates,
            "profile_id": f"{root_id}+a{ctx.iteration}",
            "parent_profile_id": ctx.profile.profile_id,
            "status": "candidate",
        },
        deep=True,
    ).with_base_dir(ctx.profile.base_dir)


class ParamsStrategy:
    """Make generation deterministic (temperature 0) if it is not already."""

    name = "params"
    max_uses = 1

    def __init__(self, root_id: str) -> None:
        self.root_id = root_id

    def propose(self, ctx: AdaptContext) -> Proposal | None:
        params = dict(ctx.profile.model.params)
        if params.get("temperature") == 0:
            return None
        params["temperature"] = 0
        model = ctx.profile.model.model_copy(update={"params": params})
        return Proposal(derive(ctx, self.root_id, model=model), self.name, "set temperature to 0")


class OutputStrategySwitch:
    """Try the other output strategy (native structured output vs schema in the prompt)
    when the candidate produces schema-invalid output."""

    name = "output_strategy"
    max_uses = 1

    def __init__(self, root_id: str) -> None:
        self.root_id = root_id

    def propose(self, ctx: AdaptContext) -> Proposal | None:
        if not any(c.signature.startswith("schema:") for c in ctx.clusters):
            return None
        new = "prompted_json" if ctx.profile.output_strategy == "json_schema" else "json_schema"
        return Proposal(
            derive(ctx, self.root_id, output_strategy=new),
            self.name,
            f"output strategy {ctx.profile.output_strategy} -> {new}",
        )


class FewShotStrategy:
    """Add worked examples from the dev split, one per failure cluster not yet covered."""

    name = "few_shots"

    def __init__(self, root_id: str, max_examples: int = 4, max_uses: int = 2) -> None:
        self.root_id = root_id
        self.max_examples = max_examples
        self.max_uses = max_uses

    def propose(self, ctx: AdaptContext) -> Proposal | None:
        existing = list(ctx.profile.prompt.few_shots)
        used = {s.source_case_id for s in existing}
        cases = {c.case_id: c for c in ctx.dev.cases}
        chosen: list[str] = []
        covered: list[str] = []
        for cluster in ctx.clusters:
            if len(existing) + len(chosen) >= self.max_examples:
                break
            if cluster.signature.startswith("error:"):
                continue  # an example cannot fix a failed call
            if any(cid in chosen for cid in cluster.case_ids):
                continue  # already covered by an example picked for another cluster
            pick = next((cid for cid in cluster.case_ids if cid not in used and cid in cases), None)
            if pick:
                chosen.append(pick)
                covered.append(cluster.signature)
        if not chosen:
            return None
        shots = existing + [
            FewShot(input=cases[cid].input, output=cases[cid].expected, source_case_id=cid)
            for cid in chosen
        ]
        prompt = ctx.profile.prompt.model_copy(update={"few_shots": shots})
        return Proposal(
            derive(ctx, self.root_id, prompt=prompt),
            self.name,
            f"added {len(chosen)} worked example(s) ({', '.join(chosen)}) for: "
            + "; ".join(covered),
        )


OPTIMISER_PROMPT = """You improve the system prompt of an LLM task so that a new model meets \
the quality bar it is measured against.

Task: {task_name} — {description}

The current system prompt is a Jinja2 template. Keep every {{{{ ... }}}} placeholder exactly as \
it is (in particular {{{{ schema_json }}}}).
<prompt>
{system}
</prompt>

The model's most frequent failures on the development set:
{failures}

Write an improved system prompt that prevents these failures without changing what the task \
asks for. Give general rules, not the answers to these examples. Reply with the new prompt \
only, between <prompt> and </prompt>."""

_PROMPT_TAGS = re.compile(r"<prompt>\s*(.*?)\s*</prompt>", re.DOTALL)


class PromptRewriteStrategy:
    """Ask an optimiser model to rewrite the system prompt from the failure clusters.

    The optimiser sees ground-truth values from the dev split: it must be a model approved
    for that data.
    """

    name = "prompt_rewrite"

    def __init__(
        self,
        root_id: str,
        optimiser: ModelAdapter,
        params: dict[str, Any] | None = None,
        max_uses: int = 2,
        top_clusters: int = 5,
    ) -> None:
        self.root_id = root_id
        self.optimiser = optimiser
        self.params = params or {}
        self.max_uses = max_uses
        self.top_clusters = top_clusters

    def _failures(self, clusters: list[FailureCluster]) -> str:
        lines = []
        for c in clusters[: self.top_clusters]:
            line = f"- {c.signature} ({c.attempts} attempts)"
            ex = next((e for e in c.examples if "expected" in e), None)
            if ex:
                line += f"; e.g. expected {ex['expected']!r}, got {ex['actual']!r}"
            lines.append(line)
        return "\n".join(lines)

    def propose(self, ctx: AdaptContext) -> Proposal | None:
        clusters = [c for c in ctx.clusters if not c.signature.startswith("error:")]
        if not clusters:
            return None
        request = OPTIMISER_PROMPT.format(
            task_name=ctx.task.name,
            description=ctx.task.description or "(no description)",
            system=ctx.profile.prompt.system,
            failures=self._failures(clusters),
        )
        reply = self.optimiser.generate(
            [Message("user", request)], output_schema=None, params=self.params
        ).text
        match = _PROMPT_TAGS.search(reply)
        new_system = (match.group(1) if match else reply).strip() + "\n"
        if (
            "{{ schema_json }}" in ctx.profile.prompt.system
            and "{{ schema_json }}" not in new_system
        ):
            new_system += "\nReturn JSON matching this JSON Schema:\n{{ schema_json }}\n"
        if new_system.strip() == ctx.profile.prompt.system.strip():
            return None
        prompt = ctx.profile.prompt.model_copy(update={"system": new_system})
        return Proposal(
            derive(ctx, self.root_id, prompt=prompt),
            self.name,
            "system prompt rewritten by the optimiser for: "
            + "; ".join(c.signature for c in clusters[: self.top_clusters]),
        )


def default_strategies(
    target: Profile, optimiser: ModelAdapter | None = None, optimiser_params: dict | None = None
) -> list[Strategy]:
    """Cheapest first: params, output strategy, prompt rewrite (if an optimiser), examples."""
    root = target.profile_id
    strategies: list[Strategy] = [ParamsStrategy(root), OutputStrategySwitch(root)]
    if optimiser is not None:
        strategies.append(PromptRewriteStrategy(root, optimiser, optimiser_params))
    strategies.append(FewShotStrategy(root))
    return strategies


@dataclass
class MigrationResult:
    final_profile: Profile
    evidence: EvidenceReport
    history: list[dict[str, Any]]
    dev_runs: list[EvalRun] = field(default_factory=list)
    holdout_runs: tuple[EvalRun, EvalRun] | None = None


def _rank(decision: GateDecision, run: EvalRun) -> tuple[int, int, float]:
    return (len(decision.failures), len(decision.warnings), -run.metrics.field_accuracy)


def migrate(
    task: Task,
    baseline: Profile,
    target: Profile,
    ground_truth: GroundTruth,
    gate: GateConfig,
    *,
    strategies: list[Strategy] | None = None,
    max_iterations: int = 4,
    repeats: int = 1,
    max_workers: int = 4,
    bootstrap_samples: int = 1000,
    probe_cases: int = 2,
    adapter_for: AdapterFactory = build_adapter,
    runs_dir: str | Path | None = None,
    on_event: Callable[[str], None] | None = None,
) -> MigrationResult:
    say = on_event or (lambda _msg: None)
    dev, holdout = ground_truth.subset("dev"), ground_truth.subset("holdout")
    strategies = strategies if strategies is not None else default_strategies(target)
    uses = {s.name: 0 for s in strategies}

    def evaluate(profile: Profile, gt: GroundTruth) -> EvalRun:
        run = run_eval(
            task, profile, gt, adapter_for(profile), repeats=repeats, max_workers=max_workers
        )
        if runs_dir is not None:
            run.save(runs_dir)
        return run

    say(f"baseline {baseline.profile_id} on dev ({len(dev.cases)} cases)")
    base_dev = evaluate(baseline, dev)

    candidate = target.model_copy(update={"status": "candidate"}).with_base_dir(target.base_dir)
    strategy_name, changes = "none", "target profile as given"
    history: list[dict[str, Any]] = []
    dev_runs: list[EvalRun] = []
    best: tuple[tuple[int, int, float], Profile, EvalRun, GateDecision] | None = None

    def probe(profile: Profile) -> str | None:
        """Try a proposal on a few dev cases first; a profile that only errors (e.g. a parameter
        the model rejects) is not worth a full run. Returns the error, or None if it works."""
        if probe_cases <= 0:
            return None
        sample = GroundTruth(
            task=dev.task, version=dev.version, cases=dev.cases[:probe_cases], split=dev.split
        )
        run = run_eval(task, profile, sample, adapter_for(profile), max_workers=max_workers)
        if run.metrics.error_rate == 1.0:
            return next(r.error for r in run.results if r.error)
        return None

    tried: set[tuple[str, str]] = set()  # (strategy, parent profile) pairs already proposed

    for iteration in range(max_iterations + 1):
        probe_error = probe(candidate) if iteration > 0 else None
        if probe_error is not None:
            history.append(
                {
                    "iteration": iteration,
                    "strategy": strategy_name,
                    "profile_id": candidate.profile_id,
                    "changes": changes,
                    "gate_outcome": "ERROR",
                    "failing_checks": [f"probe failed: {probe_error[:200]}"],
                    "field_accuracy": 0.0,
                    "run_id": None,
                }
            )
            say(f"iteration {iteration}: {candidate.profile_id} failed its probe; skipped")
        else:
            run = evaluate(candidate, dev)
            dev_runs.append(run)
            decision = evaluate_gate(
                compare(base_dev, run, bootstrap_samples=bootstrap_samples), gate
            )
            history.append(
                {
                    "iteration": iteration,
                    "strategy": strategy_name,
                    "profile_id": candidate.profile_id,
                    "changes": changes,
                    "gate_outcome": decision.outcome,
                    "failing_checks": [f"{c.name} ({c.scope})" for c in decision.failures],
                    "field_accuracy": run.metrics.field_accuracy,
                    "run_id": run.run_id,
                }
            )
            say(
                f"iteration {iteration}: {candidate.profile_id} dev gate {decision.outcome}, "
                f"field accuracy {run.metrics.field_accuracy:.1%}"
            )
            rank = _rank(decision, run)
            if best is None or rank < best[0]:
                best = (rank, candidate, run, decision)
            if decision.outcome == "PASS":
                break
        if iteration == max_iterations:
            break

        assert best is not None  # iteration 0 is always evaluated
        _, best_profile, best_run, best_decision = best
        ctx = AdaptContext(
            task=task,
            profile=best_profile,
            run=best_run,
            clusters=failure_clusters(best_run),
            dev=dev,
            decision=best_decision,
            iteration=iteration + 1,
        )
        proposal = None
        for strategy in strategies:
            key = (strategy.name, best_profile.profile_id)
            if uses[strategy.name] >= strategy.max_uses or key in tried:
                continue  # never re-run a strategy on the same starting point
            tried.add(key)
            proposal = strategy.propose(ctx)
            if proposal is not None:
                uses[strategy.name] += 1
                break
        if proposal is None:
            say("no strategy has anything left to try")
            break
        candidate, strategy_name, changes = proposal.profile, proposal.strategy, proposal.changes

    assert best is not None
    final = best[1]
    say(f"final candidate {final.profile_id}; held-out check ({len(holdout.cases)} cases)")
    base_hold, cand_hold = evaluate(baseline, holdout), evaluate(final, holdout)
    comparison = compare(base_hold, cand_hold, bootstrap_samples=bootstrap_samples)
    decision = evaluate_gate(comparison, gate)
    evidence = build_evidence(comparison, decision, base_hold, cand_hold, history)
    say(f"held-out gate: {decision.outcome}")
    return MigrationResult(
        final_profile=final,
        evidence=evidence,
        history=history,
        dev_runs=dev_runs,
        holdout_runs=(base_hold, cand_hold),
    )


__all__ = [
    "AdaptContext",
    "FewShotStrategy",
    "MigrationResult",
    "OutputStrategySwitch",
    "ParamsStrategy",
    "PromptRewriteStrategy",
    "Proposal",
    "Strategy",
    "default_strategies",
    "migrate",
]
