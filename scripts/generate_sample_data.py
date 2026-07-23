"""
Generates a small CSV of sample transactions (data/sample_transactions.csv)
useful for smoke-testing the /score endpoint without standing up Kafka.

Run: python scripts/generate_sample_data.py
"""
import csv
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_transactions.csv"

CHANNELS = ["card_present", "card_not_present", "ach", "wire", "upi", "mobile_app", "internet_banking"]
MCC = ["grocery", "electronics", "travel", "gambling", "crypto", "utilities", "restaurant"]
COUNTRIES = ["US", "IN", "GB", "NG", "SG", "AE"]


def main(n: int = 200):
    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "transaction_id", "account_id", "customer_id", "amount", "currency",
            "channel", "merchant_id", "merchant_category", "device_id",
            "ip_address", "geo_country", "geo_city", "timestamp",
        ])
        for i in range(n):
            cust = f"cust_{random.randint(0, 49):04d}"
            writer.writerow([
                str(uuid.uuid4()),
                f"acct_{cust[-4:]}",
                cust,
                round(random.uniform(5, 500), 2),
                "USD",
                random.choice(CHANNELS),
                f"merch_{random.randint(1, 200):04d}",
                random.choice(MCC),
                f"dev_{random.randint(1, 500):04d}",
                f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
                random.choice(COUNTRIES),
                "Unknown",
                (datetime.utcnow() - timedelta(minutes=random.randint(0, 500))).isoformat(),
            ])
    print(f"Wrote {n} sample transactions to {OUT_PATH}")


if __name__ == "__main__":
    main()
