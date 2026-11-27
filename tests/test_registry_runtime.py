import json

import pytest

from helpers import TASK, make_profile, responder
from llmport.adapters import FakeAdapter
from llmport.evidence import EvidenceReport
from llmport.registry import Registry, RegistryError
from llmport.runtime import NoActiveProfileError, OutputInvalidError, Portability

BASE, CAND = "t@base@v1", "t@cand@v1"


def _evidence(outcome="PASS", candidate=CAND, baseline=BASE):
    return EvidenceReport(
        report_id=f"r-{candidate}-{outcome}",
        created_at="2026-11-27T00:00:00+00:00",
        task="t",
        gt_version="v1",
        split="holdout",
        baseline={"profile_id": baseline, "model": "fake/x", "run_id": "b", "attempts": 1},
        candidate={"profile_id": candidate, "model": "fake/y", "run_id": "c", "attempts": 1},
        comparison={},
        gate={"outcome": outcome, "checks": []},
    )


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "registry")
    r.register(make_profile(BASE))
    r.approve(BASE, "Owner", initial=True, note="current production model")
    r.promote("t", BASE)
    return r


def test_initial_approval_rules(tmp_path):
    r = Registry(tmp_path)
    r.register(make_profile(BASE))
    with pytest.raises(RegistryError, match="note"):
        r.approve(BASE, "Owner", initial=True)
    with pytest.raises(RegistryError, match="no evidence"):
        r.approve(BASE, "Owner")
    with pytest.raises(RegistryError, match="approver"):
        r.approve(BASE, " ", initial=True, note="x")
    r.approve(BASE, "Owner", initial=True, note="x")
    r.promote("t", BASE)
    r.register(make_profile(CAND))
    with pytest.raises(RegistryError, match="initial approval is only"):
        r.approve(CAND, "Owner", initial=True, note="x")


def test_approval_needs_passing_evidence_against_the_active_profile(reg):
    reg.register(make_profile(CAND), _evidence("FAIL"))
    with pytest.raises(RegistryError, match="failed the gate"):
        reg.approve(CAND, "Risk")

    reg.register(make_profile("t@cand@v2"), _evidence("PASS_WITH_WARNINGS", "t@cand@v2"))
    with pytest.raises(RegistryError, match="warnings"):
        reg.approve("t@cand@v2", "Risk")
    reg.approve("t@cand@v2", "Risk", allow_warnings=True)

    reg.register(make_profile("t@cand@v3"), _evidence("PASS", "t@cand@v3", baseline="t@old"))
    with pytest.raises(RegistryError, match="active profile is"):
        reg.approve("t@cand@v3", "Risk")


def test_evidence_must_match_the_profile(reg):
    with pytest.raises(RegistryError, match="is for"):
        reg.register(make_profile(CAND), _evidence(candidate="t@someone-else"))


def test_profiles_are_immutable(reg):
    reg.register(make_profile(BASE))  # same content: fine
    with pytest.raises(RegistryError, match="immutable"):
        reg.register(make_profile(BASE, output_strategy="json_schema"))


def test_promote_canary_rollback_and_audit(reg):
    reg.register(make_profile(CAND), _evidence())
    with pytest.raises(RegistryError, match="not approved"):
        reg.promote("t", CAND)
    reg.approve(CAND, "Risk", note="looks good")
    approved = reg.evidence_for(CAND)
    assert approved.approval["approved_by"] == "Risk"

    with pytest.raises(RegistryError, match="between 0 and 100"):
        reg.set_canary("t", CAND, 150)
    reg.set_canary("t", CAND, 10)
    assert reg.state()["tasks"]["t"]["canary_pct"] == 10

    reg.promote("t", CAND)
    ts = reg.state()["tasks"]["t"]
    assert (ts["active"], ts["previous"], ts["canary"]) == (CAND, [BASE], None)

    assert reg.rollback("t") == BASE
    with pytest.raises(RegistryError, match="no previous"):
        reg.rollback("t")
    actions = [e["action"] for e in reg.audit_log()]
    assert actions == [
        "register",
        "approve",
        "promote",
        "register",
        "approve",
        "canary",
        "promote",
        "rollback",
    ]


def _port(reg, responders, **kwargs):
    return Portability(
        reg,
        [TASK],
        cache_ttl_s=0,
        adapter_for=lambda p: FakeAdapter(responders[p.profile_id]),
        **kwargs,
    )


def _tagged(tag):
    def respond(messages):
        return json.dumps({"name": tag, "amount": 1})

    return respond


def test_runtime_uses_the_active_profile_and_follows_promotion(reg):
    reg.register(make_profile(CAND), _evidence())
    reg.approve(CAND, "Risk")
    seen = []
    port = _port(
        reg,
        {BASE: _tagged("base"), CAND: _tagged("cand")},
        on_result=lambda task, r: seen.append(r.profile_id),
    )
    assert port.run("t", {"doc": "doc-1"}).output["name"] == "base"
    reg.promote("t", CAND)
    result = port.run("t", {"doc": "doc-1"})
    assert (result.output["name"], result.profile_id, result.canary) == ("cand", CAND, False)
    assert seen == [BASE, CAND]


def test_canary_routing_is_sticky_and_proportional(reg):
    reg.register(make_profile(CAND), _evidence())
    reg.approve(CAND, "Risk")
    reg.set_canary("t", CAND, 25)
    port = _port(reg, {BASE: _tagged("base"), CAND: _tagged("cand")})
    picks = [port.resolve("t", f"customer-{i}") for i in range(400)]
    share = sum(is_canary for _, is_canary in picks) / len(picks)
    assert 0.15 < share < 0.35
    assert [port.resolve("t", "customer-7") for _ in range(5)] == [picks[7]] * 5


def test_runtime_errors(reg, tmp_path):
    port = _port(reg, {BASE: lambda m: '{"name": "x"}'})  # missing amount
    with pytest.raises(OutputInvalidError) as exc:
        port.run("t", {"doc": "doc-1"})
    assert exc.value.profile_id == BASE and exc.value.errors
    with pytest.raises(KeyError):
        port.run("unknown", {})
    empty = Portability(Registry(tmp_path / "empty"), [TASK])
    with pytest.raises(NoActiveProfileError):
        empty.run("t", {"doc": "doc-1"})


def test_runtime_with_a_real_responder(reg):
    port = _port(reg, {BASE: responder()})
    assert port.run("t", {"doc": "doc-5"}).output == {"name": "N5", "amount": 5}
