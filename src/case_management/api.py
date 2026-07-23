from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.case_management.database import get_db
from src.case_management.models import FraudCase
from src.schemas import CaseStatusEnum

router = APIRouter(prefix="/cases", tags=["case-management"])


class CaseStatusUpdate(BaseModel):
    status: CaseStatusEnum
    analyst_notes: str | None = None


class CaseResponse(BaseModel):
    id: str
    transaction_id: str
    customer_id: str
    account_id: str
    amount: float
    model_score: float
    triggered_rules: list[str]
    decision: str
    status: str
    top_contributing_features: dict
    llm_summary: str | None
    analyst_notes: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


@router.get("", response_model=list[CaseResponse])
def list_cases(status: CaseStatusEnum | None = None, limit: int = 50, db: Session = Depends(get_db)):
    query = db.query(FraudCase)
    if status:
        query = query.filter(FraudCase.status == status.value)
    return query.order_by(FraudCase.created_at.desc()).limit(limit).all()


@router.get("/{case_id}", response_model=CaseResponse)
def get_case(case_id: str, db: Session = Depends(get_db)):
    case = db.query(FraudCase).filter(FraudCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return case


@router.patch("/{case_id}", response_model=CaseResponse)
def update_case_status(case_id: str, update: CaseStatusUpdate, db: Session = Depends(get_db)):
    case = db.query(FraudCase).filter(FraudCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    case.status = update.status.value
    if update.analyst_notes is not None:
        case.analyst_notes = update.analyst_notes
    db.commit()
    db.refresh(case)
    return case
