"""
Shared data contracts used across ingestion, feature engineering,
model scoring, decisioning, and case management.
Keeping these in one place enforces a single schema across the pipeline.
"""
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ChannelEnum(str, Enum):
    CARD_PRESENT = "card_present"
    CARD_NOT_PRESENT = "card_not_present"
    ACH = "ach"
    WIRE = "wire"
    UPI = "upi"
    MOBILE_APP = "mobile_app"
    INTERNET_BANKING = "internet_banking"


class Transaction(BaseModel):
    """Raw transaction event as it arrives from the payment switch / core banking event stream."""

    transaction_id: str
    account_id: str
    customer_id: str
    amount: float
    currency: str = "USD"
    channel: ChannelEnum
    merchant_id: Optional[str] = None
    merchant_category: Optional[str] = None
    device_id: Optional[str] = None
    ip_address: Optional[str] = None
    geo_country: Optional[str] = None
    geo_city: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class FeatureVector(BaseModel):
    """Engineered features computed for a single transaction at scoring time."""

    transaction_id: str
    amount: float
    amount_zscore_30d: float
    txn_count_last_1h: int
    txn_count_last_24h: int
    amount_sum_last_1h: float
    amount_sum_last_24h: float
    distinct_merchants_last_24h: int
    distinct_countries_last_24h: int
    is_new_device: bool
    is_new_country: bool
    velocity_score: float
    hour_of_day: int
    is_high_risk_mcc: bool


class RiskDecisionEnum(str, Enum):
    APPROVE = "approve"
    REVIEW = "review"
    DECLINE = "decline"


class ScoringResult(BaseModel):
    transaction_id: str
    model_score: float  # 0.0 - 1.0 probability of fraud
    triggered_rules: list[str] = Field(default_factory=list)
    decision: RiskDecisionEnum
    top_contributing_features: dict[str, float] = Field(default_factory=dict)
    scored_at: datetime = Field(default_factory=datetime.utcnow)


class CaseStatusEnum(str, Enum):
    OPEN = "open"
    IN_REVIEW = "in_review"
    CONFIRMED_FRAUD = "confirmed_fraud"
    FALSE_POSITIVE = "false_positive"
    CLOSED = "closed"
