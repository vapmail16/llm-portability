"""Versioned ground truth: inputs with known-correct outputs, tagged by slice and split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

Split = Literal["dev", "holdout"]


class Case(BaseModel):
    case_id: str
    task: str
    gt_version: str
    input: dict[str, Any]
    expected: dict[str, Any]
    slices: list[str] = Field(default_factory=list)  # e.g. "template:letter", "scan:low"
    # dev: the adaptation loop may look at it. holdout: only the final gate sees it.
    split: Split = "dev"


@dataclass
class GroundTruth:
    task: str
    version: str
    cases: list[Case]
    split: str | None = None  # set when this is a subset of one split

    def subset(self, split: Split) -> GroundTruth:
        cases = [c for c in self.cases if c.split == split]
        if not cases:
            raise ValueError(f"ground truth {self.version} has no {split!r} cases")
        return GroundTruth(task=self.task, version=self.version, cases=cases, split=split)


def load_ground_truth(path: str | Path) -> GroundTruth:
    path = Path(path)
    cases: list[Case] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate(json.loads(line)))
        except (ValueError, ValidationError) as exc:
            raise ValueError(f"{path}:{lineno}: invalid case: {exc}") from exc
    if not cases:
        raise ValueError(f"{path}: no cases")

    for attr in ("task", "gt_version"):
        values = {getattr(c, attr) for c in cases}
        if len(values) > 1:
            raise ValueError(f"{path}: cases mix several {attr} values: {sorted(values)}")
    ids = [c.case_id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate case_id: {duplicates}")

    return GroundTruth(task=cases[0].task, version=cases[0].gt_version, cases=cases)
