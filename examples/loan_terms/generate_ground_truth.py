"""Generate the synthetic loan-terms ground truth. All names and figures are made up.

Three document styles on purpose, so per-slice metrics show where a model breaks:
  formal      — facility-agreement clauses
  letter      — informal offer letter: amounts in words ("2.5 million"), dd/mm/yyyy dates,
                no governing law (expected null)
  term_sheet  — key: value lines

Every third document of each style is held out: the adaptation loop never sees it, only the
final gate does.

Run:  uv run python examples/loan_terms/generate_ground_truth.py
"""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

GT_VERSION = "v1"
N_CASES = 30
SEED = 7

BORROWERS = [
    "Northwind Logistics Ltd",
    "Bluefield Farms LLP",
    "Copperleaf Retail plc",
    "Harbour Point Holdings Ltd",
    "Greystone Engineering Ltd",
    "Meadowbank Foods Ltd",
    "Silverline Shipping Ltd",
    "Oakridge Care Homes Ltd",
]
LENDERS = ["Example Bank plc", "Sample Capital Ltd", "Demo Lending Co"]
GUARANTORS = ["Ashdown Group Ltd", "Kestrel Holdings plc", "Pinewood Investments Ltd"]
LAWS = ["England and Wales", "Scotland", "Ireland"]
CURRENCIES = ["GBP", "EUR", "USD"]
AMOUNTS = [250_000, 750_000, 1_200_000, 2_500_000, 7_750_000, 15_000_000]
RATES = [3.9, 4.25, 5.5, 6.75, 7.1]


def _long_date(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


def _amount_in_words(currency: str, amount: int) -> str:
    if amount >= 1_000_000:
        return f"{currency} {amount / 1_000_000:g} million"
    return f"{currency} {amount:,}"


def _formal(f: dict) -> str:
    guarantee = (
        f"3A. Guarantee. {f['guarantor']} guarantees the obligations of the Borrower.\n"
        if f["guarantor"]
        else ""
    )
    return (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {_long_date(f['signed'])} between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        "1. Facility. The Lender makes available a term loan facility in an aggregate amount "
        f"of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest. Interest accrues at a fixed rate of {f['rate']}% per annum.\n"
        f"3. Repayment. The loan shall be repaid in full on {_long_date(f['maturity'])}.\n"
        f"{guarantee}"
        f"4. Governing law. This agreement is governed by the laws of {f['law']}.\n"
    )


def _letter(f: dict) -> str:
    guarantee = (
        f"Our offer is conditional on a guarantee from {f['guarantor']}.\n"
        if f["guarantor"]
        else ""
    )
    return (
        "Dear Finance Director,\n"
        f"Further to our discussions, {f['lender']} is pleased to offer {f['borrower']} "
        f"a loan of {_amount_in_words(f['currency'], f['amount'])}. "
        f"The interest rate will be {f['rate']} percent a year, and everything must be paid "
        f"back by {f['maturity'].strftime('%d/%m/%Y')}.\n"
        f"{guarantee}"
        f"Yours sincerely,\n{f['lender']}\n"
    )


def _term_sheet(f: dict) -> str:
    return (
        "TERM SHEET\n"
        f"Borrower: {f['borrower']}\n"
        f"Lender: {f['lender']}\n"
        f"Principal: {f['amount']:,} {f['currency']}\n"
        f"Rate: {f['rate']}% p.a.\n"
        f"Final maturity: {f['maturity'].isoformat()}\n"
        f"Guarantor: {f['guarantor'] or 'None'}\n"
        f"Law: {f['law']}\n"
    )


TEMPLATES = [("formal", _formal), ("letter", _letter), ("term_sheet", _term_sheet)]


def build_cases() -> list[dict]:
    rng = random.Random(SEED)
    cases = []
    for i in range(N_CASES):
        style, render = TEMPLATES[i % len(TEMPLATES)]
        f = {
            "borrower": rng.choice(BORROWERS),
            "lender": rng.choice(LENDERS),
            "guarantor": rng.choice(GUARANTORS) if rng.random() < 0.5 else None,
            "law": rng.choice(LAWS),
            "currency": rng.choice(CURRENCIES),
            "amount": rng.choice(AMOUNTS),
            "rate": rng.choice(RATES),
            "signed": date(2026, rng.randint(1, 12), rng.randint(1, 28)),
            "maturity": date(rng.randint(2028, 2036), rng.randint(1, 12), rng.randint(1, 28)),
        }
        cases.append(
            {
                "case_id": f"loan-{i + 1:04d}",
                "task": "extract_loan_terms",
                "gt_version": GT_VERSION,
                "input": {"document_text": render(f)},
                "expected": {
                    "borrower_name": f["borrower"],
                    "lender_name": f["lender"],
                    "loan_amount": f["amount"],
                    "currency": f["currency"],
                    "interest_rate_pct": f["rate"],
                    "maturity_date": f["maturity"].isoformat(),
                    "governing_law": None if style == "letter" else f["law"],
                    "guarantor_name": f["guarantor"],
                },
                "slices": [
                    f"template:{style}",
                    f"guarantor:{'yes' if f['guarantor'] else 'no'}",
                ],
                "split": "holdout" if (i // len(TEMPLATES)) % 3 == 2 else "dev",
            }
        )
    return cases


def to_jsonl(cases: list[dict]) -> str:
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)


if __name__ == "__main__":
    out = Path(__file__).with_name("ground_truth.jsonl")
    out.write_text(to_jsonl(build_cases()), encoding="utf-8")
    print(f"wrote {N_CASES} cases to {out}")
