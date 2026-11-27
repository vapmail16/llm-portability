from pathlib import Path

import pytest

from helpers import TASK, make_gt, make_profile, responder
from llmport.adapt import (
    AdaptContext,
    FewShotStrategy,
    PromptRewriteStrategy,
    Proposal,
    derive,
    migrate,
)
from llmport.adapters import AdapterError, FakeAdapter
from llmport.compare import failure_clusters
from llmport.gate import GateConfig, load_gate
from llmport.ground_truth import load_ground_truth
from llmport.profiles import load_profile
from llmport.runner import run_eval
from llmport.tasks import load_task

EXAMPLE = Path(__file__).parents[1] / "examples" / "loan_terms"


@pytest.fixture(scope="module")
def loan():
    return {
        "task": load_task(EXAMPLE / "task.yaml"),
        "baseline": load_profile(EXAMPLE / "profiles" / "fake_careful.yaml"),
        "target": load_profile(EXAMPLE / "profiles" / "fake_fewshot.yaml"),
        "gt": load_ground_truth(EXAMPLE / "ground_truth.jsonl"),
        "gate": load_gate(EXAMPLE / "gate.yaml"),
    }


@pytest.fixture(scope="module")
def migration(loan):
    events = []
    result = migrate(
        loan["task"],
        loan["baseline"],
        loan["target"],
        loan["gt"],
        loan["gate"],
        bootstrap_samples=200,
        on_event=events.append,
    )
    return result, events


def test_baseline_is_perfect_and_target_starts_broken(loan):
    dev = loan["gt"].subset("dev")
    assert run_eval(loan["task"], loan["baseline"], dev).metrics.exact_match_rate == 1.0
    assert run_eval(loan["task"], loan["target"], dev).metrics.exact_match_rate < 1.0


def test_migration_adapts_cheapest_first_and_passes(migration):
    result, events = migration
    assert [h["strategy"] for h in result.history] == [
        "none",
        "params",
        "output_strategy",
        "few_shots",
    ]
    assert [h["gate_outcome"] for h in result.history] == ["FAIL", "FAIL", "FAIL", "PASS"]
    assert result.final_profile.profile_id == "extract_loan_terms@fake-fewshot@v1+a3"
    assert result.final_profile.parent_profile_id == "extract_loan_terms@fake-fewshot@v1"
    assert result.evidence.outcome == "PASS"
    assert result.evidence.split == "holdout"
    assert result.evidence.adaptation_history == result.history
    assert any("held-out gate: PASS" in e for e in events)


def test_examples_come_from_dev_only(migration, loan):
    result, _ = migration
    holdout_ids = {c.case_id for c in loan["gt"].subset("holdout").cases}
    shots = result.final_profile.prompt.few_shots
    assert shots and all(s.source_case_id not in holdout_ids for s in shots)


def test_changes_that_do_not_help_are_not_kept(migration):
    result, _ = migration
    # params and output-strategy changes did not improve the dev gate, so the final profile
    # is derived from the original target plus examples only
    assert result.final_profile.output_strategy == "prompted_json"
    assert "temperature" not in result.final_profile.model.params


def test_stops_when_nothing_is_left_to_try(loan):
    result = migrate(
        loan["task"],
        loan["baseline"],
        loan["target"],
        loan["gt"],
        loan["gate"],
        strategies=[],
        bootstrap_samples=50,
    )
    assert len(result.history) == 1
    assert result.evidence.outcome == "FAIL"


def _ctx(loan):
    dev = loan["gt"].subset("dev")
    run = run_eval(loan["task"], loan["target"], dev)
    return AdaptContext(
        task=loan["task"],
        profile=loan["target"],
        run=run,
        clusters=failure_clusters(run),
        dev=dev,
        decision=None,
        iteration=1,  # type: ignore[arg-type]
    )


def test_few_shot_strategy_covers_distinct_clusters(loan):
    proposal = FewShotStrategy("root", max_examples=4).propose(_ctx(loan))
    assert proposal is not None
    shots = proposal.profile.prompt.few_shots
    assert 1 <= len(shots) <= 4
    assert len({s.source_case_id for s in shots}) == len(shots)
    assert proposal.profile.profile_id == "root+a1"


def test_prompt_rewrite_keeps_the_schema_placeholder(loan):
    seen = []

    def optimiser(messages):
        seen.append(messages[0].content)
        return "Sure.\n<prompt>Extract loan terms. Convert '2.5 million' to 2500000.</prompt>"

    proposal = PromptRewriteStrategy("root", FakeAdapter(optimiser)).propose(_ctx(loan))
    assert proposal is not None
    system = proposal.profile.prompt.system
    assert system.startswith("Extract loan terms.")
    assert "{{ schema_json }}" in system  # re-added when the optimiser dropped it
    assert "maturity_date" in seen[0] and "{{ schema_json }}" in seen[0]


def test_prompt_rewrite_returning_the_same_prompt_is_no_proposal(loan):
    same = loan["target"].prompt.system
    strategy = PromptRewriteStrategy("root", FakeAdapter(lambda m: f"<prompt>{same}</prompt>"))
    assert strategy.propose(_ctx(loan)) is None


# ---- loop economy: probe failing proposals, never repeat a strategy from the same parent ----


SMALL_GATE = GateConfig(task="t", must_not_regress={"field_accuracy": 0.0}, per_slice=False)


class _BrokenProposal:
    """Proposes a profile whose model rejects every call (like temperature=0 on some models)."""

    name, max_uses = "broken", 5

    def __init__(self):
        self.calls = 0

    def propose(self, ctx):
        self.calls += 1
        return Proposal(
            derive(
                ctx,
                "t@cand@v1",
                model=ctx.profile.model.model_copy(update={"id": "rejects-everything"}),
            ),
            self.name,
            "use a rejected parameter",
        )


def _adapters(calls):
    def adapter_for(profile):
        def respond(messages):
            calls[profile.model.id] = calls.get(profile.model.id, 0) + 1
            if profile.model.id == "rejects-everything":
                raise AdapterError("unsupported parameter")
            wrong = set() if profile.model.id == "good" else {0, 2, 4, 6, 8, 10}
            return responder(wrong)(messages)

        return FakeAdapter(respond)

    return adapter_for


def test_probe_skips_a_proposal_that_only_errors_and_never_repeats_it():
    calls: dict[str, int] = {}
    broken = _BrokenProposal()
    result = migrate(
        TASK,
        make_profile("t@base@v1", model={"provider": "fake", "id": "good"}),
        make_profile("t@cand@v1", model={"provider": "fake", "id": "weak"}),
        make_gt(),
        SMALL_GATE,
        strategies=[broken],
        max_iterations=4,
        bootstrap_samples=50,
        adapter_for=_adapters(calls),
    )
    outcomes = [h["gate_outcome"] for h in result.history]
    assert outcomes == ["FAIL", "ERROR"]  # proposed once from the only parent, then stopped
    assert broken.calls == 1
    assert calls["rejects-everything"] == 2  # only the 2-case probe ran, not the dev split
    assert result.final_profile.model.id == "weak"
    assert "probe failed: unsupported parameter" in result.history[1]["failing_checks"][0]
