"""
Real-time feature store backed by Redis.

Maintains rolling per-customer aggregates (transaction counts, sums, distinct
merchants/countries, devices seen) using sorted sets keyed by timestamp so we
can cheaply compute "last 1h" / "last 24h" windows without scanning a
database on every transaction. This is the pattern used by the "Feature
Store" box in the AI/ML layer of the target-state architecture.
"""
import json
import time
from datetime import datetime

import redis

from src.config import settings
from src.schemas import Transaction

_redis_client: redis.Redis | None = None


def get_redis() -> redis.Redis:
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            decode_responses=True,
        )
    return _redis_client


def _txn_key(customer_id: str) -> str:
    return f"fraud:txns:{customer_id}"


def _device_key(customer_id: str) -> str:
    return f"fraud:devices:{customer_id}"


def _country_key(customer_id: str) -> str:
    return f"fraud:countries:{customer_id}"


def record_transaction(txn: Transaction) -> None:
    """Persist a transaction into the rolling window store. Call this AFTER scoring."""
    r = get_redis()
    now_ts = time.time()
    payload = json.dumps({"amount": txn.amount, "merchant_id": txn.merchant_id, "ts": now_ts})

    pipe = r.pipeline()
    pipe.zadd(_txn_key(txn.customer_id), {payload: now_ts})
    pipe.expire(_txn_key(txn.customer_id), settings.feature_ttl_seconds)

    if txn.device_id:
        pipe.sadd(_device_key(txn.customer_id), txn.device_id)
        pipe.expire(_device_key(txn.customer_id), settings.feature_ttl_seconds)

    if txn.geo_country:
        pipe.sadd(_country_key(txn.customer_id), txn.geo_country)
        pipe.expire(_country_key(txn.customer_id), settings.feature_ttl_seconds)

    pipe.execute()


def get_recent_transactions(customer_id: str, window_seconds: int) -> list[dict]:
    r = get_redis()
    now_ts = time.time()
    raw = r.zrangebyscore(_txn_key(customer_id), now_ts - window_seconds, now_ts)
    return [json.loads(item) for item in raw]


def is_known_device(customer_id: str, device_id: str | None) -> bool:
    if not device_id:
        return False
    r = get_redis()
    return bool(r.sismember(_device_key(customer_id), device_id))


def is_known_country(customer_id: str, country: str | None) -> bool:
    if not country:
        return False
    r = get_redis()
    return bool(r.sismember(_country_key(customer_id), country))


def prune_old_entries(customer_id: str, max_age_seconds: int = 30 * 86400) -> None:
    """Housekeeping: drop entries older than the retention window."""
    r = get_redis()
    now_ts = time.time()
    r.zremrangebyscore(_txn_key(customer_id), 0, now_ts - max_age_seconds)
