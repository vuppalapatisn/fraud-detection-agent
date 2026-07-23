from src.decision.decision_service import _fuse
from src.schemas import RiskDecisionEnum


def test_low_score_no_rules_approves():
    assert _fuse(0.1, []) == RiskDecisionEnum.APPROVE


def test_mid_score_goes_to_review():
    assert _fuse(0.5, []) == RiskDecisionEnum.REVIEW


def test_high_score_declines():
    assert _fuse(0.95, []) == RiskDecisionEnum.DECLINE


def test_any_soft_rule_forces_review_even_with_low_score():
    assert _fuse(0.1, ["HIGH_VELOCITY_1H"]) == RiskDecisionEnum.REVIEW


def test_hard_rule_forces_decline_even_with_low_score():
    assert _fuse(0.05, ["SANCTIONED_COUNTRY"]) == RiskDecisionEnum.DECLINE
