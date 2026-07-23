"""
FastAPI application exposing:
  - POST /score        synchronous transaction scoring (for channels that need
                        an inline decision, e.g. card authorization)
  - GET/PATCH /cases    case management for fraud analysts
  - GET /health         liveness/readiness probe

Run locally: uvicorn src.api.main:app --reload
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from sqlalchemy.orm import Session

from src.case_management.api import router as cases_router
from src.case_management.case_creator import maybe_create_case
from src.case_management.database import get_db, init_db
from src.decision.decision_service import score_transaction
from src.features import feature_store as fs
from src.features.feature_engineering import build_feature_vector
from src.schemas import ScoringResult, Transaction
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("Fraud Detection Agent API started")
    yield
    logger.info("Fraud Detection Agent API shutting down")


app = FastAPI(
    title="Fraud Detection Agent",
    description="Real-time transaction anomaly scoring agent for the AI-Enabled Digital Bank architecture",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(cases_router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoringResult)
def score(txn: Transaction, db: Session = Depends(get_db)):
    """
    Synchronous scoring path -- used when a channel (e.g. card authorization,
    real-time payments) needs an inline approve/review/decline decision
    before the transaction is allowed to proceed, rather than an async
    Kafka-driven flow.
    """
    fv = build_feature_vector(txn)
    result = score_transaction(txn, fv)
    fs.record_transaction(txn)
    maybe_create_case(db, txn, result)
    return result
