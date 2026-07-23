"""
GenAI assistant that turns a raw scored transaction + rule triggers into a
plain-English investigation brief for a fraud analyst -- this is the
"layer your own GenAI/LLM assistant on top for analyst case summarization
and investigation support" piece referenced in the architecture discussion.
It does NOT make the accept/decline decision; that stays with the
deterministic rules engine + model (see decision_service.py) so the
compliance-critical decision path remains auditable and reproducible.
"""
from anthropic import Anthropic

from src.config import settings
from src.schemas import ScoringResult, Transaction
from src.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are a fraud investigation assistant supporting human analysts at a bank.
You will be given a transaction, its model risk score, contributing features, and any
triggered business rules. Write a concise investigation brief for the analyst:

1. One-sentence summary of why this transaction was flagged.
2. The 2-3 most suspicious signals, explained in plain language (not jargon).
3. A suggested next investigative step (e.g., "contact customer to verify",
   "check for linked accounts", "compare against known mule account patterns").
4. Do not state a final fraud/not-fraud conclusion -- that decision belongs to the analyst.
Keep the brief under 120 words."""


def _get_client() -> Anthropic:
    return Anthropic(api_key=settings.anthropic_api_key)


def summarize_case(txn: Transaction, result: ScoringResult) -> str:
    if not settings.anthropic_api_key or settings.anthropic_api_key == "your_api_key_here":
        logger.warning("ANTHROPIC_API_KEY not configured; returning template summary")
        return _fallback_summary(txn, result)

    client = _get_client()
    user_content = (
        f"Transaction: {txn.model_dump_json()}\n\n"
        f"Scoring result: {result.model_dump_json()}"
    )

    try:
        response = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=300,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        text_blocks = [block.text for block in response.content if block.type == "text"]
        return "\n".join(text_blocks).strip()
    except Exception as exc:  # noqa: BLE001 -- degrade gracefully, never block the case pipeline
        logger.error(f"LLM summarization failed for txn={txn.transaction_id}: {exc}")
        return _fallback_summary(txn, result)


def _fallback_summary(txn: Transaction, result: ScoringResult) -> str:
    rules = ", ".join(result.triggered_rules) or "none"
    top_feats = ", ".join(result.top_contributing_features.keys()) or "n/a"
    return (
        f"Transaction {txn.transaction_id} for ${txn.amount:.2f} on {txn.channel.value} "
        f"scored {result.model_score:.2f} risk. Triggered rules: {rules}. "
        f"Top contributing signals: {top_feats}. Recommend manual review."
    )
