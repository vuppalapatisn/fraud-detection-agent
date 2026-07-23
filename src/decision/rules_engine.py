"""
Deterministic business rules that run alongside the ML model. Rules exist
because (a) regulators/auditors want hard, explainable red-lines that don't
depend on a model's judgment, and (b) some fraud typologies (sanctioned
countries, structuring thresholds) are compliance requirements, not
statistical patterns. Mirrors the "Business Rules Engine" box in the
Orchestration & Integration Layer of the target-state architecture.
"""
from src.schemas import FeatureVector, Transaction

SANCTIONED_COUNTRIES = {"NG", "IR", "KP", "SY"}  # illustrative only
LARGE_AMOUNT_THRESHOLD = 10000.0
STRUCTURING_THRESHOLD = 9000.0  # just under common reporting thresholds


def evaluate_rules(txn: Transaction, fv: FeatureVector) -> list[str]:
    """Returns a list of triggered rule names. Empty list == no hard rule fired."""
    triggered: list[str] = []

    if txn.geo_country in SANCTIONED_COUNTRIES:
        triggered.append("SANCTIONED_COUNTRY")

    if txn.amount >= LARGE_AMOUNT_THRESHOLD:
        triggered.append("LARGE_AMOUNT_SINGLE_TXN")

    if STRUCTURING_THRESHOLD <= txn.amount < LARGE_AMOUNT_THRESHOLD:
        triggered.append("POSSIBLE_STRUCTURING")

    if fv.is_new_device and fv.is_new_country:
        triggered.append("NEW_DEVICE_AND_NEW_COUNTRY")

    if fv.txn_count_last_1h >= 5:
        triggered.append("HIGH_VELOCITY_1H")

    if fv.is_high_risk_mcc and fv.amount_zscore_30d > 3:
        triggered.append("HIGH_RISK_MCC_AND_AMOUNT_OUTLIER")

    return triggered


# Rules that, on their own, force a decline regardless of model score
HARD_DECLINE_RULES = {"SANCTIONED_COUNTRY"}
