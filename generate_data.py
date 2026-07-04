"""
ComplaintIQ — Synthetic Data Generator
Generates a realistic synthetic bank-complaints dataset for portfolio/demo use.
No real customer data is used or required.
"""
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

N_COMPLAINTS = 6000
START_DATE = datetime(2024, 7, 1)
END_DATE = datetime(2026, 6, 30)

CATEGORIES = {
    "ATM/Debit Card Issues": [
        "ATM debited Rs {amt} but cash was not dispensed at {branch} branch ATM on {date}.",
        "Debit card transaction of Rs {amt} failed but amount was deducted from my account.",
        "My debit card got stuck in the ATM machine at {branch} and was not returned.",
        "Unauthorized ATM withdrawal of Rs {amt} noticed in my statement, transaction ref {ref}.",
        "ATM dispensed fake/torn currency notes worth Rs {amt} at {branch} branch.",
    ],
    "Credit Card Disputes": [
        "Credit card billed for a transaction of Rs {amt} that I never made, ref {ref}.",
        "Excess interest and late payment charges of Rs {amt} levied on my credit card without notice.",
        "Credit card reward points worth Rs {amt} were not credited despite eligible purchases.",
        "My credit card application was rejected without any valid reason being communicated.",
        "Duplicate billing of Rs {amt} observed on credit card statement for the same merchant.",
    ],
    "Internet/Mobile Banking": [
        "Funds transfer of Rs {amt} via mobile banking failed but amount was debited, ref {ref}.",
        "Unable to login to net banking portal since {date}, OTP not received on registered mobile.",
        "UPI transaction of Rs {amt} shows debited but beneficiary did not receive the amount.",
        "Mobile banking app crashes repeatedly while attempting to view account statement.",
        "Unauthorized login attempt detected on my net banking account leading to loss of Rs {amt}.",
    ],
    "Loans & Advances": [
        "Loan EMI of Rs {amt} deducted twice in the same month for loan account at {branch} branch.",
        "Foreclosure charges of Rs {amt} levied on home loan despite RBI guidelines against such charges.",
        "Loan sanction delayed beyond {days} days without any communication from {branch} branch.",
        "Incorrect CIBIL reporting due to bank's error in loan account marked as {branch} defaulter.",
        "Processing fee of Rs {amt} charged for personal loan application that was later rejected.",
    ],
    "Deposit Accounts": [
        "Fixed deposit of Rs {amt} matured on {date} but proceeds not credited to my savings account.",
        "Minimum balance charges of Rs {amt} deducted despite maintaining required balance.",
        "Interest on savings account not credited correctly for the quarter ending {date}.",
        "Account frozen without prior intimation, unable to access funds of Rs {amt}.",
        "Cheque of Rs {amt} deposited on {date} was dishonoured due to bank's internal error.",
    ],
    "Mis-selling of Third Party Products": [
        "Insurance policy worth Rs {amt} sold to me without proper disclosure of terms at {branch} branch.",
        "Mutual fund investment of Rs {amt} was made without my consent during account opening.",
        "Bank staff misrepresented a fixed deposit scheme as insurance product, loss of Rs {amt}.",
        "Pressured into buying a policy of Rs {amt} to get loan approved at {branch} branch.",
        "Third-party investment product mis-sold with false assurance of guaranteed returns.",
    ],
    "Charges Without Notice": [
        "SMS alert charges of Rs {amt} deducted without prior notice or consent.",
        "Annual maintenance charges of Rs {amt} levied without any communication.",
        "Rs {amt} deducted as account closure charges which were not disclosed at account opening.",
        "Locker rent of Rs {amt} increased without prior notice to the customer.",
        "Cheque book issuance charges of Rs {amt} applied without informing the customer.",
    ],
    "Remittances (NEFT/RTGS/IMPS)": [
        "NEFT transfer of Rs {amt} initiated on {date} not credited to beneficiary account, ref {ref}.",
        "RTGS transaction of Rs {amt} stuck in processing for over {days} days.",
        "IMPS transfer failed but Rs {amt} was debited from my account and not reversed.",
        "Wrong beneficiary credited due to bank error for remittance of Rs {amt}.",
        "Delay of {days} days in reversal of failed NEFT transaction worth Rs {amt}.",
    ],
    "Pension Related": [
        "Pension of Rs {amt} for the month not credited to my account at {branch} branch.",
        "Family pension not started despite submission of all documents {days} days ago.",
        "Incorrect pension amount of Rs {amt} credited compared to sanctioned pension order.",
        "Life certificate submitted but pension of Rs {amt} still on hold since {date}.",
        "Arrears of Rs {amt} on revised pension not disbursed despite multiple follow-ups.",
    ],
    "Locker Facility": [
        "Locker rent of Rs {amt} debited twice for the same financial year at {branch} branch.",
        "Access to locker denied without valid reason at {branch} branch on {date}.",
        "Locker allotment pending for over {days} days despite deposit of Rs {amt}.",
        "Items missing from locker post bank's renovation work at {branch} branch.",
        "Nomination update for locker not processed despite submission {days} days ago.",
    ],
}

CHANNELS = ["Branch", "ATM", "Net Banking", "Mobile App", "Call Centre", "Email", "Ombudsman Portal"]
REGIONS = ["North", "South", "East", "West", "Central"]
BRANCHES = ["Andheri", "Connaught Place", "Koramangala", "Salt Lake", "Anna Nagar",
            "Civil Lines", "Banjara Hills", "Vashi", "Indiranagar", "Park Street"]
PRIORITY = ["Low", "Medium", "High", "Critical"]

# Emerging-issue injection: simulate a spike in specific categories in recent months
# to give the trend-detection module something real to find.
SPIKE_CATEGORY_1 = "Internet/Mobile Banking"   # spikes in the last 2 months
SPIKE_CATEGORY_2 = "Mis-selling of Third Party Products"  # gradual rise over last quarter


def random_date():
    delta = (END_DATE - START_DATE).days
    return START_DATE + timedelta(days=random.randint(0, delta))


def weighted_date_for_spike(category):
    """Bias dates toward the recent period for categories we want to show as emerging issues."""
    total_days = (END_DATE - START_DATE).days
    if category == SPIKE_CATEGORY_1:
        # 55% of these complaints fall in the last 45 days
        if random.random() < 0.55:
            return END_DATE - timedelta(days=random.randint(0, 45))
        return START_DATE + timedelta(days=random.randint(0, total_days))
    if category == SPIKE_CATEGORY_2:
        if random.random() < 0.4:
            return END_DATE - timedelta(days=random.randint(0, 90))
        return START_DATE + timedelta(days=random.randint(0, total_days))
    return random_date()


rows = []
categories_list = list(CATEGORIES.keys())
# base weights, then spike categories get an extra multiplier applied via extra sampling below
weights = np.array([12, 11, 14, 10, 10, 7, 9, 8, 6, 6], dtype=float)
weights = weights / weights.sum()

for i in range(N_COMPLAINTS):
    category = np.random.choice(categories_list, p=weights)
    template = random.choice(CATEGORIES[category])
    amt = random.choice([250, 500, 999, 1500, 2500, 5000, 8500, 12000, 25000, 45000, 75000])
    days = random.choice([3, 5, 7, 10, 15, 21, 30, 45, 60])
    ref = f"TXN{random.randint(100000,999999)}"
    branch = random.choice(BRANCHES)
    date_obj = weighted_date_for_spike(category)
    text = template.format(amt=amt, branch=branch, ref=ref, days=days,
                            date=date_obj.strftime("%d-%b-%Y"))

    # Add free-text noise (customer phrasing, filler, typos) so the text isn't
    # perfectly separable by template alone — keeps the classification task realistic.
    prefixes = ["", "Respected Sir/Madam, ", "This is regarding my complaint. ", "Dear Bank, ",
                "I want to raise a serious concern. ", "Kindly look into this urgently. "]
    suffixes = ["", " Please resolve at the earliest.", " I have already visited the branch twice.",
                " No response received till date.", " This is causing me a lot of inconvenience.",
                " Kindly escalate if required."]
    text = random.choice(prefixes) + text + random.choice(suffixes)
    if random.random() < 0.12:
        text = text.replace("account", "acount").replace("transaction", "transcation")

    resolution_status = np.random.choice(
        ["Resolved", "Pending", "Escalated"], p=[0.68, 0.22, 0.10]
    )
    resolution_days = int(np.random.gamma(2.0, 4.0)) + 1 if resolution_status == "Resolved" else None
    sentiment_score = round(np.random.normal(loc=-0.35, scale=0.35), 2)
    sentiment_score = max(-1.0, min(0.3, sentiment_score))

    rows.append({
        "complaint_id": f"CMP{100000+i}",
        "date": date_obj.strftime("%Y-%m-%d"),
        "channel": random.choice(CHANNELS),
        "region": random.choice(REGIONS),
        "branch": branch,
        "category": category,
        "complaint_text": text,
        "priority": random.choices(PRIORITY, weights=[0.35, 0.35, 0.22, 0.08])[0],
        "resolution_status": resolution_status,
        "resolution_days": resolution_days,
        "sentiment_score": sentiment_score,
        "customer_age": int(np.clip(np.random.normal(40, 13), 19, 78)),
    })

df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
out_path = "/home/claude/complaintiq/data/bank_complaints.csv"
df.to_csv(out_path, index=False)
print(f"Generated {len(df)} synthetic complaints -> {out_path}")
print(df["category"].value_counts())
