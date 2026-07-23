import uuid
from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.case_management.database import Base


class FraudCase(Base):
    __tablename__ = "fraud_cases"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    transaction_id: Mapped[str] = mapped_column(String, index=True)
    customer_id: Mapped[str] = mapped_column(String, index=True)
    account_id: Mapped[str] = mapped_column(String, index=True)
    amount: Mapped[float] = mapped_column(Float)
    model_score: Mapped[float] = mapped_column(Float)
    triggered_rules: Mapped[list] = mapped_column(JSON, default=list)
    decision: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="open")
    top_contributing_features: Mapped[dict] = mapped_column(JSON, default=dict)
    raw_transaction: Mapped[dict] = mapped_column(JSON, default=dict)
    llm_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
