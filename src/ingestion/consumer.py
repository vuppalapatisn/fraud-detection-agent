"""
Consumes raw transaction events from Kafka and runs them through the full
pipeline: feature engineering -> model scoring + rules -> decision fusion ->
case creation (for review/decline) -> publish decision back to Kafka so
downstream systems (core banking, payments switch, notifications) can act
on it in real time.

Run: python -m src.ingestion.consumer
"""
import json

from kafka import KafkaConsumer, KafkaProducer

from src.case_management.case_creator import maybe_create_case
from src.case_management.database import SessionLocal, init_db
from src.config import settings
from src.decision.decision_service import score_transaction
from src.features import feature_store as fs
from src.features.feature_engineering import build_feature_vector
from src.schemas import Transaction
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_consumer() -> KafkaConsumer:
    return KafkaConsumer(
        settings.kafka_transactions_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id=settings.kafka_consumer_group,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="latest",
        enable_auto_commit=True,
    )


def get_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
    )


def process_transaction(txn: Transaction, producer: KafkaProducer) -> None:
    fv = build_feature_vector(txn)
    result = score_transaction(txn, fv)

    # Persist the raw event into rolling windows AFTER scoring so the
    # transaction being scored doesn't leak into its own features.
    fs.record_transaction(txn)

    db = SessionLocal()
    try:
        maybe_create_case(db, txn, result)
    finally:
        db.close()

    producer.send(settings.kafka_decisions_topic, value=result.model_dump(mode="json"))


def run():
    init_db()
    consumer = get_consumer()
    producer = get_producer()

    logger.info(f"Fraud detection consumer listening on '{settings.kafka_transactions_topic}'")
    try:
        for message in consumer:
            try:
                txn = Transaction(**message.value)
                process_transaction(txn, producer)
            except Exception as exc:  # noqa: BLE001 -- never let one bad event kill the consumer
                logger.error(f"Failed to process message: {exc}")
    except KeyboardInterrupt:
        logger.info("Consumer stopped by user")
    finally:
        producer.flush()
        producer.close()
        consumer.close()


if __name__ == "__main__":
    run()
