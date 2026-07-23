"""
Turns a raw Transaction + Redis feature-store lookups into the FeatureVector
the model expects. Runs synchronously in the scoring path, so every
computation here must be O(1) / O(log n) against Redis -- no full scans.
"""
import statistics
from datetime import datetime

from src.features import feature_store as fs
from src.schemas import FeatureVector, Transaction

HIGH_RISK_MCC = {"gambling", "crypto"}

ONE_HOUR = 3600
ONE_DAY = 86400
THIRTY_DAYS = 30 * ONE_DAY


def build_feature_vector(txn: Transaction) -> FeatureVector:
    recent_30d = fs.get_recent_transactions(txn.customer_id, THIRTY_DAYS)
    recent_24h = [t for t in recent_30d if t["ts"] >= datetime.utcnow().timestamp() - ONE_DAY]
    recent_1h = [t for t in recent_30d if t["ts"] >= datetime.utcnow().timestamp() - ONE_HOUR]

    amounts_30d = [t["amount"] for t in recent_30d] or [txn.amount]
    mean_30d = statistics.mean(amounts_30d)
    stdev_30d = statistics.pstdev(amounts_30d) if len(amounts_30d) > 1 else 1.0
    stdev_30d = stdev_30d or 1.0  # avoid div by zero
    amount_zscore = (txn.amount - mean_30d) / stdev_30d

    distinct_merchants_24h = len({t.get("merchant_id") for t in recent_24h if t.get("merchant_id")})

    is_new_device = not fs.is_known_device(txn.customer_id, txn.device_id)
    is_new_country = not fs.is_known_country(txn.customer_id, txn.geo_country)

    # Simple heuristic velocity score: weighted combination, clipped to [0, 1]
    velocity_raw = (
        0.4 * min(len(recent_1h) / 5, 1.0)
        + 0.3 * min(abs(amount_zscore) / 5, 1.0)
        + 0.15 * (1.0 if is_new_device else 0.0)
        + 0.15 * (1.0 if is_new_country else 0.0)
    )

    return FeatureVector(
        transaction_id=txn.transaction_id,
        amount=txn.amount,
        amount_zscore_30d=round(amount_zscore, 4),
        txn_count_last_1h=len(recent_1h),
        txn_count_last_24h=len(recent_24h),
        amount_sum_last_1h=round(sum(t["amount"] for t in recent_1h), 2),
        amount_sum_last_24h=round(sum(t["amount"] for t in recent_24h), 2),
        distinct_merchants_last_24h=distinct_merchants_24h,
        distinct_countries_last_24h=len({t.get("geo_country") for t in recent_24h if t.get("geo_country")}),
        is_new_device=is_new_device,
        is_new_country=is_new_country,
        velocity_score=round(velocity_raw, 4),
        hour_of_day=txn.timestamp.hour,
        is_high_risk_mcc=(txn.merchant_category in HIGH_RISK_MCC) if txn.merchant_category else False,
    )
