from sqlalchemy.orm import Session

from src.case_management.llm_summarizer import summarize_case
from src.case_management.models import FraudCase
from src.schemas import RiskDecisionEnum, ScoringResult, Transaction
from src.utils.logger import get_logger

logger = get_logger(__name__)


def maybe_create_case(db: Session, txn: Transaction, result: ScoringResult) -> FraudCase | None:
    """
    Only opens an investigation case for REVIEW/DECLINE outcomes -- approved
    transactions flow straight through without consuming analyst time.
    """
    if result.decision == RiskDecisionEnum.APPROVE:
        return None

    llm_summary = summarize_case(txn, result)

    case = FraudCase(
        transaction_id=txn.transaction_id,
        customer_id=txn.customer_id,
        account_id=txn.account_id,
        amount=txn.amount,
        model_score=result.model_score,
        triggered_rules=result.triggered_rules,
        decision=result.decision.value,
        status="open",
        top_contributing_features=result.top_contributing_features,
        raw_transaction=txn.model_dump(mode="json"),
        llm_summary=llm_summary,
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    logger.info(f"Opened case={case.id} for txn={txn.transaction_id} decision={result.decision.value}")
    return case
