"""The profile registry: which profile each task runs on, and the governed path to change it.

    register  -> store an immutable copy of a profile (+ its evidence report)
    approve   -> a named person signs off; refused unless the evidence passed the gate
                 against the task's *current* active profile
    canary    -> send a share of traffic to an approved profile
    promote   -> make an approved profile active (the hot-swap); the old one is kept
    rollback  -> one step back to the previous active profile

Everything is a file under one directory, every change is appended to `audit.jsonl`, and
state is replaced atomically. One writer at a time (the CLI or one deploy job).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llmport.evidence import EvidenceReport
from llmport.profiles import Profile, load_profile, save_profile


class RegistryError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


class Registry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._state_path = self.root / "state.json"
        self._audit_path = self.root / "audit.jsonl"

    # ---- state -----------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        if not self._state_path.exists():
            return {"tasks": {}, "profiles": {}}
        return json.loads(self._state_path.read_text(encoding="utf-8"))

    def state_mtime(self) -> float:
        return self._state_path.stat().st_mtime if self._state_path.exists() else 0.0

    def _save(self, state: dict[str, Any], action: str, actor: str, **details: Any) -> None:
        _atomic_write(self._state_path, json.dumps(state, indent=2, sort_keys=True))
        self.root.mkdir(parents=True, exist_ok=True)
        entry = {"at": _now(), "action": action, "actor": actor, **details}
        with self._audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def _task_state(self, state: dict[str, Any], task: str) -> dict[str, Any]:
        return state["tasks"].setdefault(
            task, {"active": None, "previous": [], "canary": None, "canary_pct": 0}
        )

    def _profile_entry(self, state: dict[str, Any], profile_id: str) -> dict[str, Any]:
        entry = state["profiles"].get(profile_id)
        if entry is None:
            raise RegistryError(f"profile {profile_id!r} is not registered")
        return entry

    def audit_log(self) -> list[dict[str, Any]]:
        if not self._audit_path.exists():
            return []
        return [json.loads(line) for line in self._audit_path.read_text("utf-8").splitlines()]

    # ---- operations --------------------------------------------------------------------

    def register(
        self, profile: Profile, evidence: EvidenceReport | None = None, actor: str = "cli"
    ) -> None:
        state = self.state()
        path = self.root / "profiles" / f"{_slug(profile.profile_id)}.yaml"
        existing = state["profiles"].get(profile.profile_id)
        if existing is not None:
            if self.load_profile(profile.profile_id).content() != profile.content():
                raise RegistryError(
                    f"profile {profile.profile_id!r} is already registered with different "
                    "content; profiles are immutable, give the new one a new id"
                )
        else:
            stored = profile.model_copy(update={"status": "candidate"}).with_base_dir(
                profile.base_dir
            )
            save_profile(stored, path)
            existing = state["profiles"][profile.profile_id] = {
                "task": profile.task,
                "file": str(path.relative_to(self.root)),
                "status": "candidate",
                "evidence": None,
                "approval": None,
            }
        if evidence is not None:
            if evidence.candidate["profile_id"] != profile.profile_id:
                raise RegistryError(
                    f"evidence {evidence.report_id} is for {evidence.candidate['profile_id']!r},"
                    f" not {profile.profile_id!r}"
                )
            ev_path = self.root / "evidence" / f"{evidence.report_id}.json"
            _atomic_write(ev_path, json.dumps(evidence.to_dict(), indent=2, default=str))
            existing["evidence"] = str(ev_path.relative_to(self.root))
        self._save(
            state,
            "register",
            actor,
            profile_id=profile.profile_id,
            evidence=evidence.report_id if evidence else None,
        )

    def load_profile(self, profile_id: str) -> Profile:
        entry = self._profile_entry(self.state(), profile_id)
        profile = load_profile(self.root / entry["file"])
        return profile.model_copy(update={"status": entry["status"]}).with_base_dir(
            profile.base_dir
        )

    def evidence_for(self, profile_id: str) -> EvidenceReport | None:
        entry = self._profile_entry(self.state(), profile_id)
        return EvidenceReport.load(self.root / entry["evidence"]) if entry["evidence"] else None

    def approve(
        self,
        profile_id: str,
        approver: str,
        *,
        allow_warnings: bool = False,
        initial: bool = False,
        note: str = "",
    ) -> None:
        if not approver.strip():
            raise RegistryError("an approver name is required")
        state = self.state()
        entry = self._profile_entry(state, profile_id)
        task = self._task_state(state, entry["task"])
        if entry["status"] == "approved":
            raise RegistryError(f"{profile_id!r} is already approved")

        if initial:
            if task["active"] is not None:
                raise RegistryError(
                    f"task {entry['task']!r} already has an active profile; an initial "
                    "approval is only for the first profile of a task"
                )
            if not note.strip():
                raise RegistryError("an initial approval needs a note saying why it is trusted")
        else:
            evidence = self.evidence_for(profile_id)
            if evidence is None:
                raise RegistryError(f"{profile_id!r} has no evidence report; register one")
            if evidence.outcome == "FAIL":
                raise RegistryError(f"evidence {evidence.report_id} failed the gate")
            if evidence.outcome == "PASS_WITH_WARNINGS" and not allow_warnings:
                raise RegistryError(
                    f"evidence {evidence.report_id} passed with warnings; approving needs an "
                    "explicit sign-off (allow_warnings)"
                )
            if task["active"] is not None and evidence.baseline["profile_id"] != task["active"]:
                raise RegistryError(
                    f"evidence compares against {evidence.baseline['profile_id']!r} but the "
                    f"active profile is {task['active']!r}; re-run the migration"
                )

        approval = {"approved_by": approver, "approved_at": _now(), "note": note}
        entry["status"], entry["approval"] = "approved", approval
        if entry["evidence"]:
            ev_path = self.root / entry["evidence"]
            evidence = EvidenceReport.load(ev_path)
            evidence.approval = approval
            _atomic_write(ev_path, json.dumps(evidence.to_dict(), indent=2, default=str))
        self._save(state, "approve", approver, profile_id=profile_id, initial=initial, note=note)

    def _require_approved(self, state: dict[str, Any], task: str, profile_id: str) -> None:
        entry = self._profile_entry(state, profile_id)
        if entry["task"] != task:
            raise RegistryError(f"{profile_id!r} is a profile for task {entry['task']!r}")
        if entry["status"] != "approved":
            raise RegistryError(f"{profile_id!r} is not approved")

    def set_canary(self, task: str, profile_id: str | None, pct: float, actor: str = "cli") -> None:
        if not 0 <= pct <= 100:
            raise RegistryError("canary percentage must be between 0 and 100")
        state = self.state()
        ts = self._task_state(state, task)
        if profile_id is not None:
            self._require_approved(state, task, profile_id)
            if profile_id == ts["active"]:
                raise RegistryError(f"{profile_id!r} is already active")
        ts["canary"], ts["canary_pct"] = profile_id, pct if profile_id else 0
        self._save(state, "canary", actor, task=task, profile_id=profile_id, pct=pct)

    def promote(self, task: str, profile_id: str, actor: str = "cli") -> None:
        state = self.state()
        self._require_approved(state, task, profile_id)
        ts = self._task_state(state, task)
        if ts["active"] == profile_id:
            raise RegistryError(f"{profile_id!r} is already active")
        if ts["active"] is not None:
            ts["previous"].append(ts["active"])
        ts["active"] = profile_id
        if ts["canary"] == profile_id:
            ts["canary"], ts["canary_pct"] = None, 0
        self._save(state, "promote", actor, task=task, profile_id=profile_id)

    def rollback(self, task: str, actor: str = "cli") -> str:
        state = self.state()
        ts = self._task_state(state, task)
        if not ts["previous"]:
            raise RegistryError(f"task {task!r} has no previous profile to roll back to")
        rolled_back = ts["active"]
        ts["active"] = ts["previous"].pop()
        ts["canary"], ts["canary_pct"] = None, 0
        self._save(state, "rollback", actor, task=task, from_profile=rolled_back, to=ts["active"])
        return ts["active"]

    def status(self) -> dict[str, Any]:
        return self.state()
