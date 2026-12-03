"""Generate the synthetic labelled datasets used by this project.

Everything here is invented for this portfolio project: synthetic loan /
account-agreement clauses and synthetic account records. No real agreement
text, no employer data, no real customer data. The clauses are short,
template-based sentences written for this project so the classifier has
something realistic-but-clearly-synthetic to learn from.

Run:  python -m src.data_generator --out data
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

LABELS = [
    "interest_rate",
    "repayment",
    "fees_charges",
    "default_termination",
    "collateral",
    "disclosure_privacy",
]

# Each label: 20 hand-written synthetic clause templates.
# Placeholders are filled from small word banks so the 120 rows are not
# exact duplicates, while staying clearly synthetic.
CLAUSES = {
    "interest_rate": [
        "The annual interest rate on this synthetic loan is {rate}% fixed for the first {n} months.",
        "Interest accrues daily on the outstanding balance at a variable rate of {rate}% per year.",
        "The borrower will pay interest at {rate}% per annum, calculated on a 365-day year.",
        "After the introductory period, the interest rate will adjust to {rate}% plus the reference rate.",
        "Interest is charged at {rate}% per year and is payable monthly in arrears.",
        "The fixed interest rate of {rate}% applies until the loan is repaid in full.",
        "A variable interest rate starting at {rate}% may increase or decrease each quarter.",
        "Interest on overdue amounts accrues at {rate}% per year until paid.",
        "The annual percentage rate for this synthetic account is {rate}% including standard charges.",
        "Interest will be calculated at {rate}% per annum on the daily outstanding balance.",
        "The lender may change the variable interest rate, currently {rate}%, with 30 days notice.",
        "No interest is charged during the first {n} days; thereafter interest accrues at {rate}% per year.",
        "The interest rate is capped at {rate}% per year for the life of this synthetic loan.",
        "Interest at {rate}% per year is added to the balance on the last day of each month.",
        "The promotional interest rate of {rate}% ends after {n} months and then the standard rate applies.",
        "Interest is payable at {rate}% per annum in monthly instalments together with principal.",
        "The rate of interest is {rate}% per year, fixed, and will not change during the term.",
        "If the reference rate rises, the interest rate, now {rate}%, will rise by the same amount.",
        "Interest accrues at {rate}% per annum from the date the funds are drawn down.",
        "The borrower agrees to pay interest at {rate}% per year on any amount outstanding.",
    ],
    "repayment": [
        "The borrower will repay the loan in {n} equal monthly instalments starting next month.",
        "Repayments are due on the {d}th of each month by direct debit from the nominated account.",
        "The borrower may make extra repayments at any time without an early repayment charge.",
        "Each monthly repayment covers interest first and then reduces the principal balance.",
        "The loan term is {n} months, with the final repayment due on the maturity date.",
        "Repayments must be received by the due date; late payments may attract a fee.",
        "The borrower may repay the full outstanding balance early by giving 7 days notice.",
        "Monthly repayments will be collected automatically on the agreed payment date.",
        "If a repayment date falls on a weekend, the payment will be taken on the next working day.",
        "The borrower can change the repayment date once per year by contacting the lender.",
        "Repayments are applied first to any fees, then to interest, then to principal.",
        "The minimum monthly repayment is the amount shown on the monthly statement.",
        "A repayment holiday of up to {n} months may be agreed in writing in advance.",
        "The borrower must maintain sufficient funds for each scheduled repayment.",
        "Overpayments of more than $500 in a month will reduce the remaining loan term.",
        "The first repayment is due {n} days after the loan funds are paid out.",
        "Repayments will continue until the outstanding balance and interest are paid in full.",
        "The borrower may increase the monthly repayment amount at any time on request.",
        "Missed repayments will be added to the balance and interest will accrue on them.",
        "The repayment schedule in the annex shows {n} monthly instalments of equal amount.",
    ],
    "fees_charges": [
        "A one-off arrangement fee of ${fee} is payable when the loan is set up.",
        "A late payment fee of ${fee} applies if a repayment is more than 7 days overdue.",
        "The monthly account maintenance fee is ${fee} and is charged on the first of each month.",
        "An early repayment charge of {rate}% of the amount repaid early may apply.",
        "A fee of ${fee} is charged for each paper statement requested by the borrower.",
        "If a direct debit fails, a failed payment fee of ${fee} will be charged.",
        "The lender may charge a fee of ${fee} for providing a copy of the agreement.",
        "An annual service fee of ${fee} is payable on each anniversary of the loan.",
        "A fee of ${fee} applies for changing the repayment date more than once per year.",
        "Charges for optional services are listed in the tariff and are payable monthly.",
        "A valuation fee of ${fee} is payable before the security is assessed.",
        "The borrower will pay a fee of ${fee} for each additional card issued on the account.",
        "A fee of ${fee} is charged if the account goes over its agreed limit.",
        "The lender may vary the fees in this section by giving 30 days written notice.",
        "No fee is charged for the first replacement card; later replacements cost ${fee} each.",
        "A fee of ${fee} applies to payments made by cheque rather than by direct debit.",
        "The account fee of ${fee} per month is waived while the balance is above $5,000.",
        "A fee of ${fee} is payable for each reminder letter sent after a missed payment.",
        "Fees are added to the outstanding balance and interest accrues on them at the loan rate.",
        "The total fees payable under this synthetic agreement are capped at ${fee} per year.",
    ],
    "default_termination": [
        "If the borrower misses {n} consecutive repayments, the loan is in default.",
        "On default, the lender may demand immediate repayment of the full outstanding balance.",
        "The lender may terminate this agreement by giving {n} days written notice.",
        "Failure to pay any amount when due is an event of default under this agreement.",
        "On default, the lender may suspend further drawdowns until the default is cured.",
        "The borrower may terminate the agreement early by repaying the full balance.",
        "If the borrower provides false information, the lender may treat the loan as in default.",
        "After default, the lender may take steps to recover the debt, including legal action.",
        "The agreement ends automatically if the borrower becomes insolvent.",
        "The lender will give {n} days to remedy a default before taking further action.",
        "On termination, all amounts outstanding become immediately due and payable.",
        "The borrower must notify the lender immediately if they cannot make a repayment.",
        "Repeated late payments over {n} months may be treated as an event of default.",
        "The lender may terminate the agreement if the security is no longer adequate.",
        "Default interest may be charged on overdue amounts until they are paid in full.",
        "Either party may end the agreement early by giving written notice as set out here.",
        "If the borrower dies, the outstanding balance becomes payable from their estate.",
        "The lender may close the account after {n} months of inactivity with written notice.",
        "Breach of any term of this agreement may be treated as a default by the lender.",
        "On termination, the borrower must return any cards and destroy any cheques issued.",
    ],
    "collateral": [
        "The loan is secured by a charge over the property described in the schedule.",
        "The borrower grants the lender a security interest in the vehicle identified here.",
        "The collateral must be insured at all times for its full replacement value.",
        "The borrower must not sell or dispose of the collateral without the lender's consent.",
        "The lender may inspect the collateral on reasonable notice during the loan term.",
        "If the collateral is damaged, the borrower must notify the lender within 7 days.",
        "The security created by this agreement covers the loan and all interest and fees.",
        "The borrower warrants that they own the collateral free of other charges.",
        "The lender may take possession of the collateral if the loan is in default.",
        "The collateral will be released when the loan is repaid in full.",
        "The borrower must keep the collateral in good repair throughout the term.",
        "Any proceeds from selling the collateral will be applied to the outstanding balance.",
        "The lender may register its security interest in the collateral with the relevant authority.",
        "The borrower must not create any further charge over the collateral without consent.",
        "The collateral is valued at ${fee} for the purposes of this synthetic agreement.",
        "If the value of the collateral falls, the lender may ask for additional security.",
        "The security interest continues until all amounts under the agreement are paid.",
        "The borrower agrees to sign any document needed to perfect the lender's security.",
        "The collateral may not be moved outside the country without the lender's consent.",
        "On full repayment, the lender will discharge the security over the collateral.",
    ],
    "disclosure_privacy": [
        "The lender will collect personal data only as needed to administer this account.",
        "Personal data will not be shared with third parties except as described in the privacy notice.",
        "The borrower may request a copy of the personal data held about them at any time.",
        "The lender will keep the borrower's information secure and will not sell it.",
        "Credit reference agencies may be consulted when the application is assessed.",
        "The borrower consents to the lender sharing data with its service providers for account administration.",
        "Personal data will be retained for {n} years after the account closes, then deleted.",
        "The borrower will be told if their personal data is involved in a security incident.",
        "Marketing messages will only be sent if the borrower has opted in to receive them.",
        "The lender's privacy notice explains how personal data is used and the borrower's rights.",
        "The borrower must tell the lender promptly if their contact details change.",
        "Data may be transferred outside the country only with appropriate safeguards in place.",
        "The borrower has the right to ask for inaccurate personal data to be corrected.",
        "The lender will disclose information to regulators where it is legally required to do so.",
        "Call recordings may be kept for training and for resolving disputes about the account.",
        "The borrower may withdraw consent for marketing at any time without affecting the loan.",
        "Aggregated, anonymised data may be used to improve the lender's services.",
        "The lender will not use the borrower's data for purposes unrelated to this agreement.",
        "A data protection officer can be contacted using the details in the privacy notice.",
        "The borrower will receive a copy of this agreement and the privacy notice before signing.",
    ],
}

RATES = [3.5, 4.9, 5.25, 6.75, 7.9, 9.99, 12.5]
FEES = [25, 35, 50, 75, 99, 150, 250]


def generate_clauses(seed: int = 42) -> pd.DataFrame:
    """Return the 120-row synthetic clause dataset (20 per label)."""
    rng = random.Random(seed)
    rows = []
    for label, templates in CLAUSES.items():
        for i, template in enumerate(templates):
            text = template.format(
                rate=rng.choice(RATES),
                n=rng.choice([3, 6, 12, 24, 36, 60]),
                d=rng.choice([1, 5, 15, 28]),
                fee=rng.choice(FEES),
            )
            rows.append({"clause_id": f"{label[:4]}-{i+1:02d}", "text": text, "label": label})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def generate_accounts(seed: int = 42, n_normal: int = 200, n_anomaly: int = 10) -> pd.DataFrame:
    """Synthetic account records for the anomaly-detection demo.

    Normal rows are drawn around plausible ranges; anomaly rows are
    deliberately out-of-range (very large amounts, many late days, very
    low balances). ``is_anomaly`` is the ground-truth flag for evaluation
    only — the IsolationForest model never sees it during training.
    """
    rng = random.Random(seed)
    import numpy as np

    np_rng = np.random.default_rng(seed)
    normal = pd.DataFrame({
        "account_id": [f"ACC-{i+1:04d}" for i in range(n_normal)],
        "monthly_amount": np_rng.normal(1200, 250, n_normal).clip(200, 3000).round(2),
        "transaction_count": np_rng.normal(28, 8, n_normal).clip(5, 60).astype(int),
        "avg_balance": np_rng.normal(4500, 1200, n_normal).clip(500, 12000).round(2),
        "days_late": np_rng.integers(0, 4, n_normal),
        "is_anomaly": 0,
    })
    anomalies = pd.DataFrame({
        "account_id": [f"ACC-A{i+1:02d}" for i in range(n_anomaly)],
        "monthly_amount": [rng.choice([15000, 22000, 9800]) for _ in range(n_anomaly)],
        "transaction_count": [rng.choice([180, 240, 150]) for _ in range(n_anomaly)],
        "avg_balance": [rng.choice([45, 120, 300]) for _ in range(n_anomaly)],
        "days_late": [rng.choice([45, 60, 90]) for _ in range(n_anomaly)],
        "is_anomaly": 1,
    })
    return pd.concat([normal, anomalies], ignore_index=True).sample(
        frac=1.0, random_state=seed
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic datasets.")
    parser.add_argument("--out", default="data", help="Output directory for CSVs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clauses = generate_clauses(args.seed)
    accounts = generate_accounts(args.seed)
    clauses.to_csv(out / "clauses.csv", index=False)
    accounts.to_csv(out / "synthetic_accounts.csv", index=False)
    print(f"Wrote {len(clauses)} clauses -> {out / 'clauses.csv'}")
    print(f"Wrote {len(accounts)} accounts ({int(accounts['is_anomaly'].sum())} anomalies) "
          f"-> {out / 'synthetic_accounts.csv'}")
    print("Label counts:"); print(clauses["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
