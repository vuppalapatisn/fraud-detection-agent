"""
Fuses the ML model score with rule-engine outputs into a single decision:
approve / review / decline. This is the "Decision Orchestration" capability
in the target-state architecture -- the last mile that turns a probability
into an operational action the bank can act on in real time.
"""
from src.decision.rules_engine import HARD_DECLINE_RULES, evaluate_rules
from src.models.predict import get_model
from src.schemas import FeatureVector, RiskDecisionEnum, ScoringResult, Transaction
from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def score_transaction(txn: Transaction, fv: FeatureVector) -> ScoringResult:
    model = get_model()
    model_score, top_features = model.score(fv)
    triggered_rules = evaluate_rules(txn, fv)

    decision = _fuse(model_score, triggered_rules)

    result = ScoringResult(
        transaction_id=txn.transaction_id,
        model_score=round(model_score, 4),
        triggered_rules=triggered_rules,
        decision=decision,
        top_contributing_features=top_features,
    )

    logger.info(
        f"txn={txn.transaction_id} score={result.model_score} "
        f"rules={triggered_rules} decision={decision.value}"
    )
    return result


def _fuse(model_score: float, triggered_rules: list[str]) -> RiskDecisionEnum:
    # Hard rules always win, regardless of model confidence (compliance requirement)
    if any(rule in HARD_DECLINE_RULES for rule in triggered_rules):
        return RiskDecisionEnum.DECLINE

    if model_score >= settings.model_threshold_decline:
        return RiskDecisionEnum.DECLINE

    if model_score >= settings.model_threshold_review or triggered_rules:
        return RiskDecisionEnum.REVIEW

    return RiskDecisionEnum.APPROVE
