"""
Transaction stream simulator.

In production this role is played by the core banking / payments switch
publishing real transaction events onto Kafka (see the "Event Streaming Layer"
in the target-state architecture). This module lets you run the whole
pipeline end-to-end locally without a live payments feed.
"""
import json
import random
import time
import uuid
from datetime import datetime

from kafka import KafkaProducer

from src.config import settings
from src.schemas import ChannelEnum, Transaction
from src.utils.logger import get_logger

logger = get_logger(__name__)

MERCHANT_CATEGORIES = ["grocery", "electronics", "travel", "gambling", "crypto", "utilities", "restaurant"]
HIGH_RISK_MCC = {"gambling", "crypto"}
COUNTRIES = ["US", "IN", "GB", "NG", "SG", "AE"]

# A small pool of "known" customers so we can simulate repeat behavior
CUSTOMER_POOL = [f"cust_{i:04d}" for i in range(50)]


def _random_transaction() -> Transaction:
    customer_id = random.choice(CUSTOMER_POOL)
    is_fraud_like = random.random() < 0.05  # ~5% synthetic anomalies

    amount = round(random.uniform(5, 500), 2)
    if is_fraud_like:
        amount = round(random.uniform(2000, 15000), 2)  # unusually large

    return Transaction(
        transaction_id=str(uuid.uuid4()),
        account_id=f"acct_{customer_id[-4:]}",
        customer_id=customer_id,
        amount=amount,
        currency="USD",
        channel=random.choice(list(ChannelEnum)),
        merchant_id=f"merch_{random.randint(1, 200):04d}",
        merchant_category=random.choice(MERCHANT_CATEGORIES) if not is_fraud_like else "crypto",
        device_id=f"dev_{random.randint(1, 500):04d}" if not is_fraud_like else f"dev_new_{uuid.uuid4().hex[:6]}",
        ip_address=f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}",
        geo_country=random.choice(COUNTRIES) if not is_fraud_like else random.choice(["NG", "AE"]),
        geo_city="Unknown",
        timestamp=datetime.utcnow(),
    )


def run(rate_per_sec: float = 5.0, max_events: int | None = None):
    producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
    )

    logger.info(f"Starting transaction simulator -> topic={settings.kafka_transactions_topic}")
    count = 0
    try:
        while max_events is None or count < max_events:
            txn = _random_transaction()
            producer.send(
                settings.kafka_transactions_topic,
                key=txn.account_id,
                value=txn.model_dump(),
            )
            count += 1
            if count % 50 == 0:
                logger.info(f"Produced {count} transactions")
            time.sleep(1.0 / rate_per_sec)
    except KeyboardInterrupt:
        logger.info("Simulator stopped by user")
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    run(rate_per_sec=5.0)
