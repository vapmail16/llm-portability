"""Offline stand-in "models" for demos and tests. They are rule-based, not LLMs.

regex_extractor    deliberately naive: right on formal agreements and term sheets, but on
                   informal offer letters it reads "2.5 million" as 2.5, leaves dates as
                   dd/mm/yyyy and invents a governing law that is not stated.
careful_extractor  right on every style: plays the current, approved model (the baseline).
fewshot_learner    behaves like regex_extractor until its prompt contains a worked example of
                   an offer letter, then like careful_extractor: plays a new model that the
                   adaptation loop can fix by adding examples.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

from llmport.normaliser import REPAIR_PREFIX


def _find(text: str, *patterns: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1).strip()
    return None


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value.replace(",", "").rstrip("."))
    except ValueError:
        return None


def _document_index(messages) -> int:
    """The real input: the last user message that is not a repair request."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "user" and not messages[i].content.startswith(REPAIR_PREFIX):
            return i
    raise ValueError("no user message")


def _amount(doc: str, careful: bool) -> float | None:
    value = _find(doc, r"amount of [A-Z]{3} ([\d,]+(?:\.\d+)?)", r"Principal:\s*([\d,]+)")
    if value is not None:
        return _number(value)
    if careful:
        match = re.search(r"loan of [A-Z]{3} ([\d.,]*\d)( million)?\.", doc)
        if not match:
            return None
        number = _number(match.group(1))
        return None if number is None else number * (1_000_000 if match.group(2) else 1)
    return _number(_find(doc, r"loan of [A-Z]{3} ([\d.,]+)"))


def _maturity(doc: str, careful: bool) -> str | None:
    long_date = _find(doc, r"repaid in full on (\d{1,2} [A-Za-z]+ \d{4})")
    if long_date:
        return datetime.strptime(long_date, "%d %B %Y").date().isoformat()
    iso = _find(doc, r"Final maturity:\s*(\d{4}-\d{2}-\d{2})")
    if iso:
        return iso
    slashed = _find(doc, r"paid back by (\S+?)\.?\n")
    if slashed and careful:
        try:
            return datetime.strptime(slashed, "%d/%m/%Y").date().isoformat()
        except ValueError:
            return slashed
    return slashed


def _extract(doc: str, careful: bool) -> str:
    guarantor = _find(
        doc,
        r"3A\. Guarantee\. (.+?) guarantees",
        r"Guarantor:\s*(.+)",
        r"guarantee from (.+?)\.\n",
    )
    law = _find(doc, r"governed by the laws of (.+?)\.", r"Law:\s*(.+)")
    output = {
        "borrower_name": _find(
            doc, r'and (.+?) \(the "Borrower"\)', r"Borrower:\s*(.+)", r"to offer (.+?) a loan"
        ),
        "lender_name": _find(
            doc, r'between (.+?) \(the "Lender"\)', r"Lender:\s*(.+)", r"discussions, (.+?) is"
        ),
        "loan_amount": _amount(doc, careful),
        "currency": _find(
            doc, r"amount of ([A-Z]{3})", r"Principal:\s*[\d,]+ ([A-Z]{3})", r"loan of ([A-Z]{3})"
        ),
        "interest_rate_pct": _number(
            _find(
                doc,
                r"([\d.]+)% per annum",
                r"Rate:\s*([\d.]+)%",
                r"interest rate will be ([\d.]+) percent",
            )
        ),
        "maturity_date": _maturity(doc, careful),
        # The naive default when no law is stated is the "hallucination" the eval catches.
        "governing_law": law if (law or careful) else "England and Wales",
        "guarantor_name": None if guarantor in (None, "None") else guarantor,
    }
    return json.dumps(output)


def regex_extractor(messages) -> str:
    return _extract(messages[_document_index(messages)].content, careful=False)


def careful_extractor(messages) -> str:
    return _extract(messages[_document_index(messages)].content, careful=True)


def fewshot_learner(messages) -> str:
    i = _document_index(messages)
    saw_letter_example = any(m.role == "user" and "Dear " in m.content for m in messages[:i])
    return _extract(messages[i].content, careful=saw_letter_example)
