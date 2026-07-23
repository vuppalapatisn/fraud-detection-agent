from datetime import datetime

import pytest

from src.decision.rules_engine import evaluate_rules
from src.schemas import ChannelEnum, FeatureVector, Transaction


def _base_txn(**overrides) -> Transaction:
    defaults = dict(
        transaction_id="txn_1",
        account_id="acct_1",
        customer_id="cust_1",
        amount=100.0,
        currency="USD",
        channel=ChannelEnum.CARD_NOT_PRESENT,
        merchant_id="merch_1",
        merchant_category="grocery",
        device_id="dev_1",
        ip_address="1.2.3.4",
        geo_country="US",
        geo_city="Unknown",
        timestamp=datetime.utcnow(),
    )
    defaults.update(overrides)
    return Transaction(**defaults)


def _base_fv(**overrides) -> FeatureVector:
    defaults = dict(
        transaction_id="txn_1",
        amount=100.0,
        amount_zscore_30d=0.5,
        txn_count_last_1h=1,
        txn_count_last_24h=3,
        amount_sum_last_1h=100.0,
        amount_sum_last_24h=300.0,
        distinct_merchants_last_24h=2,
        distinct_countries_last_24h=1,
        is_new_device=False,
        is_new_country=False,
        velocity_score=0.1,
        hour_of_day=12,
        is_high_risk_mcc=False,
    )
    defaults.update(overrides)
    return FeatureVector(**defaults)


def test_no_rules_triggered_for_normal_transaction():
    txn = _base_txn()
    fv = _base_fv()
    assert evaluate_rules(txn, fv) == []


def test_sanctioned_country_rule():
    txn = _base_txn(geo_country="NG")
    fv = _base_fv()
    assert "SANCTIONED_COUNTRY" in evaluate_rules(txn, fv)


def test_large_amount_rule():
    txn = _base_txn(amount=15000.0)
    fv = _base_fv(amount=15000.0)
    assert "LARGE_AMOUNT_SINGLE_TXN" in evaluate_rules(txn, fv)


def test_structuring_rule():
    txn = _base_txn(amount=9500.0)
    fv = _base_fv(amount=9500.0)
    assert "POSSIBLE_STRUCTURING" in evaluate_rules(txn, fv)


def test_new_device_and_country_rule():
    txn = _base_txn()
    fv = _base_fv(is_new_device=True, is_new_country=True)
    assert "NEW_DEVICE_AND_NEW_COUNTRY" in evaluate_rules(txn, fv)


def test_high_velocity_rule():
    txn = _base_txn()
    fv = _base_fv(txn_count_last_1h=6)
    assert "HIGH_VELOCITY_1H" in evaluate_rules(txn, fv)


def test_high_risk_mcc_and_outlier_amount():
    txn = _base_txn(merchant_category="crypto")
    fv = _base_fv(is_high_risk_mcc=True, amount_zscore_30d=4.2)
    assert "HIGH_RISK_MCC_AND_AMOUNT_OUTLIER" in evaluate_rules(txn, fv)
