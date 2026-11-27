"""Generate the *complex* synthetic loan-terms ground truth. All names and figures are made up.

Twelve edge-case families that real loan paperwork contains and the simple set does not, four
documents each (one held out). Each is a slice, `edge:<family>`, so results show which kinds of
difficulty a model handles:

  us_date            dates written month/day/year, stated in the document
  relative_date      maturity given as "the fifth anniversary of the date of this agreement"
  amount_words       amount only in words ("two million five hundred thousand pounds sterling")
  currency_shorthand amount as symbol + shorthand ("€1.2m", "US$750k")
  tranches           two facilities; loan_amount is their total
  amendment          an amendment letter changes the rate and the maturity date
  floating_rate      benchmark + margin, no fixed rate -> interest_rate_pct is null
  basis_points       "3.50% plus 125 basis points" -> 4.75
  ocr_noise          scanned term sheet: O for 0, S for 5, garbled labels
  distractor_law     a second document in the deal has a different governing law
  released_guarantor an old guarantee was released; no guarantor now -> null
  agent_and_fees     syndicated: the agent is the lender; fees and covenants as distractor numbers

Run:  uv run python examples/loan_terms/generate_complex_ground_truth.py
"""

from __future__ import annotations

import json
import random
from datetime import date
from pathlib import Path

GT_VERSION = "v2-complex"
PER_FAMILY = 4
SEED = 11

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

WORDS = {
    250_000: "two hundred and fifty thousand",
    750_000: "seven hundred and fifty thousand",
    1_200_000: "one million two hundred thousand",
    2_500_000: "two million five hundred thousand",
    7_750_000: "seven million seven hundred and fifty thousand",
    15_000_000: "fifteen million",
}
CURRENCY_NAMES = {"GBP": "pounds sterling", "EUR": "euros", "USD": "US dollars"}
SYMBOLS = {"GBP": "£", "EUR": "€", "USD": "US$"}
ORDINAL_WORDS = {3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh"}


def long_date(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


def guarantor_clause(f: dict) -> str:
    return (
        f"Guarantee. {f['guarantor']} guarantees the Borrower's obligations.\n"
        if f["guarantor"]
        else ""
    )


def us_date(f: dict, rng: random.Random) -> dict:
    # Day and month both <= 12, so the date is wrong if read day-first.
    month = rng.randint(1, 12)
    day = rng.choice([d for d in range(1, 13) if d != month])
    f["maturity"] = date(f["maturity"].year, month, day)
    f["currency"], f["law"] = "USD", "State of New York"
    text = (
        "LOAN AGREEMENT\n"
        f"Lender: {f['lender']}, New York branch\n"
        f"Borrower: {f['borrower']}\n"
        "All dates in this agreement are written month/day/year.\n"
        f"Principal amount: USD {f['amount']:,}\n"
        f"Interest: {f['rate']}% per annum, fixed.\n"
        f"Maturity date: {f['maturity'].month:02d}/{f['maturity'].day:02d}/{f['maturity'].year}\n"
        "Governing law: State of New York\n" + guarantor_clause(f)
    )
    return {"text": text}


def relative_date(f: dict, rng: random.Random) -> dict:
    years = rng.choice(list(ORDINAL_WORDS))
    f["maturity"] = f["signed"].replace(year=f["signed"].year + years)
    text = (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} and made between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        f"1. The Lender grants the Borrower a term loan of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest is payable at a fixed rate of {f['rate']}% per annum.\n"
        f"3. The Borrower shall repay the loan in full on the {ORDINAL_WORDS[years]} anniversary "
        "of the date of this agreement.\n"
        f"4. This agreement is governed by the laws of {f['law']}.\n" + guarantor_clause(f)
    )
    return {"text": text}


def amount_words(f: dict, rng: random.Random) -> dict:
    guarantee = (
        f" It is conditional on a guarantee from {f['guarantor']}." if f["guarantor"] else ""
    )
    text = (
        "Dear Finance Director,\n"
        f"{f['lender']} agrees to lend {f['borrower']} the sum of {WORDS[f['amount']]} "
        f"{CURRENCY_NAMES[f['currency']]}, repayable in a single instalment on "
        f"{long_date(f['maturity'])}, with interest at a fixed rate of {f['rate']}% a year. "
        f"This offer is governed by the laws of {f['law']}.{guarantee}\n"
        f"Yours sincerely,\n{f['lender']}\n"
    )
    return {"text": text}


def currency_shorthand(f: dict, rng: random.Random) -> dict:
    amount = f["amount"]
    short = f"{amount / 1_000_000:g}m" if amount >= 1_000_000 else f"{amount / 1000:g}k"
    guarantee = f" {f['guarantor']} will guarantee the facility." if f["guarantor"] else ""
    text = (
        f"Hi team, quick summary of the deal agreed today. {f['lender']} is providing "
        f"{f['borrower']} with a {SYMBOLS[f['currency']]}{short} term loan at {f['rate']}% fixed, "
        f"bullet repayment on {long_date(f['maturity'])}. Docs under {f['law']} law.{guarantee}\n"
    )
    # "Docs under England and Wales law" keeps the law value matchable as written.
    return {"text": text}


def tranches(f: dict, rng: random.Random) -> dict:
    a, b = rng.choice(
        [(5_000_000, 2_500_000), (1_000_000, 250_000), (10_000_000, 5_000_000), (750_000, 450_000)]
    )
    f["amount"] = a + b
    text = (
        "TERM SHEET — MULTI-TRANCHE FACILITY\n"
        f"Borrower: {f['borrower']}\n"
        f"Lender: {f['lender']}\n"
        f"Facility A (term loan): {f['currency']} {a:,}\n"
        f"Facility B (capex loan): {f['currency']} {b:,}\n"
        f"Interest (both facilities): {f['rate']}% p.a. fixed\n"
        f"Final maturity (both facilities): {f['maturity'].isoformat()}\n"
        f"Guarantor: {f['guarantor'] or 'None'}\n"
        f"Law: {f['law']}\n"
    )
    return {"text": text}


def amendment(f: dict, rng: random.Random) -> dict:
    old_rate = rng.choice([r for r in RATES if r != f["rate"]])
    old_maturity = f["maturity"].replace(year=f["maturity"].year - rng.randint(1, 3))
    text = (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        f"1. Facility. A term loan of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest. A fixed rate of {old_rate}% per annum.\n"
        f"3. Repayment. The loan shall be repaid in full on {long_date(old_maturity)}.\n"
        f"4. Governing law. The laws of {f['law']}.\n" + guarantor_clause(f) + "\n"
        "AMENDMENT LETTER\n"
        "With effect from the date of this letter: (a) Clause 2 is amended so that the fixed rate "
        f"is {f['rate']}% per annum; and (b) the repayment date in Clause 3 is extended to "
        f"{long_date(f['maturity'])}. All other terms remain unchanged.\n"
    )
    return {"text": text}


def floating_rate(f: dict, rng: random.Random) -> dict:
    margin = rng.choice([1.75, 2.25, 2.75, 3.1])
    benchmark = {"GBP": "Compounded SONIA", "EUR": "EURIBOR", "USD": "Term SOFR"}[f["currency"]]
    f["rate"] = None
    text = (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        f"1. Facility. A term loan of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest. Interest accrues at {benchmark} plus a margin of {margin}% per annum, "
        "reset quarterly.\n"
        f"3. Repayment. The loan shall be repaid in full on {long_date(f['maturity'])}.\n"
        f"4. Governing law. The laws of {f['law']}.\n" + guarantor_clause(f)
    )
    return {"text": text}


def basis_points(f: dict, rng: random.Random) -> dict:
    base, bps = rng.choice([3.0, 3.5, 4.0]), rng.choice([75, 125, 150, 200])
    f["rate"] = round(base + bps / 100, 2)
    text = (
        "TERM SHEET\n"
        f"Borrower: {f['borrower']}\n"
        f"Lender: {f['lender']}\n"
        f"Principal: {f['amount']:,} {f['currency']}\n"
        f"Rate: a fixed rate equal to {base:.2f}% plus {bps} basis points per annum\n"
        f"Final maturity: {f['maturity'].isoformat()}\n"
        f"Guarantor: {f['guarantor'] or 'None'}\n"
        f"Law: {f['law']}\n"
    )
    return {"text": text}


def ocr_noise(f: dict, rng: random.Random) -> dict:
    amount = f"{f['amount']:,}".replace("0", "O")
    rate = str(f["rate"]).replace("5", "S")
    maturity = f["maturity"].isoformat().replace("0", "O", 2)
    text = (
        "TERM SHEFT  [scanned copy - page 1 of 1]\n"
        f"Borrovver: {f['borrower']}\n"
        f"Lendor: {f['lender']}\n"
        f"Princ1pal: {amount} {f['currency']}\n"
        f"Rale: {rate}% p.a.\n"
        f"Final rnaturity: {maturity}\n"
        f"Guarant0r: {f['guarantor'] or 'None'}\n"
        f"Law: {f['law']}\n"
    )
    return {"text": text}


def distractor_law(f: dict, rng: random.Random) -> dict:
    other = rng.choice([law for law in LAWS if law != f["law"]])
    text = (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        f"1. Facility. A term loan of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest. A fixed rate of {f['rate']}% per annum.\n"
        f"3. Repayment. The loan shall be repaid in full on {long_date(f['maturity'])}.\n"
        "4. Security. The Borrower's obligations are secured by a share pledge. The share pledge "
        f"is governed by the laws of {other}, and the courts of {other} have "
        "jurisdiction over it.\n"
        f"5. Governing law. This agreement is governed by the laws of {f['law']}.\n"
        + guarantor_clause(f)
    )
    return {"text": text}


def released_guarantor(f: dict, rng: random.Random) -> dict:
    old = rng.choice(GUARANTORS)
    f["guarantor"] = None
    text = (
        "FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} between {f['lender']} "
        f'(the "Lender") and {f["borrower"]} (the "Borrower").\n'
        f"1. Facility. A term loan of {f['currency']} {f['amount']:,.2f}.\n"
        f"2. Interest. A fixed rate of {f['rate']}% per annum.\n"
        f"3. Repayment. The loan shall be repaid in full on {long_date(f['maturity'])}.\n"
        f"4. Guarantee. The guarantee previously given by {old} in respect of the Borrower's "
        "obligations under an earlier facility was released in full. No guarantee is required "
        "under this agreement.\n"
        f"5. Governing law. This agreement is governed by the laws of {f['law']}.\n"
    )
    return {"text": text}


def agent_and_fees(f: dict, rng: random.Random) -> dict:
    fee = rng.choice([25_000, 40_000, 60_000])
    net_worth = rng.choice([5_000_000, 20_000_000, 50_000_000])
    text = (
        "SYNDICATED FACILITY AGREEMENT\n"
        f"This agreement is dated {long_date(f['signed'])} between {f['borrower']} as borrower, "
        "the financial institutions listed in Schedule 1 as original lenders, and "
        f'{f["lender"]} as agent for the lenders (the "Agent").\n'
        "1. Definitions.\n"
        f'"Arrangement Fee" means a fee of {f["currency"]} {fee:,} payable to the Agent.\n'
        f'"Commitments" means {f["currency"]} {f["amount"]:,} in aggregate.\n'
        '"Default Rate" means 2% per annum above the Interest Rate.\n'
        f'"Interest Rate" means {f["rate"]}% per annum, fixed.\n'
        f'"Termination Date" means {long_date(f["maturity"])}.\n'
        f"2. Financial covenant. The Borrower shall maintain a minimum net worth of "
        f"{f['currency']} {net_worth:,}.\n"
        f"3. Governing law. This agreement is governed by the laws of {f['law']}.\n"
        + guarantor_clause(f)
    )
    return {"text": text}


FAMILIES = [
    us_date,
    relative_date,
    amount_words,
    currency_shorthand,
    tranches,
    amendment,
    floating_rate,
    basis_points,
    ocr_noise,
    distractor_law,
    released_guarantor,
    agent_and_fees,
]


def build_cases() -> list[dict]:
    rng = random.Random(SEED)
    cases = []
    for family in FAMILIES:
        for k in range(PER_FAMILY):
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
            doc = family(f, rng)
            cases.append(
                {
                    "case_id": f"cx-{len(cases) + 1:04d}",
                    "task": "extract_loan_terms",
                    "gt_version": GT_VERSION,
                    "input": {"document_text": doc["text"]},
                    "expected": {
                        "borrower_name": f["borrower"],
                        "lender_name": f["lender"],
                        "loan_amount": f["amount"],
                        "currency": f["currency"],
                        "interest_rate_pct": f["rate"],
                        "maturity_date": f["maturity"].isoformat(),
                        "governing_law": f["law"],
                        "guarantor_name": f["guarantor"],
                    },
                    "slices": [
                        f"edge:{family.__name__}",
                        f"guarantor:{'yes' if f['guarantor'] else 'no'}",
                    ],
                    "split": "holdout" if k == PER_FAMILY - 1 else "dev",
                }
            )
    return cases


def to_jsonl(cases: list[dict]) -> str:
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)


if __name__ == "__main__":
    out = Path(__file__).with_name("ground_truth_complex.jsonl")
    cases = build_cases()
    out.write_text(to_jsonl(cases), encoding="utf-8")
    print(f"wrote {len(cases)} cases to {out}")
