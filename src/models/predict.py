"""
Loads the trained fraud model once (singleton) and exposes a scoring
function that returns both a probability and the top contributing features
(via SHAP) so the decision can be explained to a fraud analyst or a
regulator -- this is the "explainability" requirement called out across
every vendor platform (Feedzai's Whitebox AI, Hawk AI's explainable outputs).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import shap
from joblib import load

from src.config import settings
from src.schemas import FeatureVector
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FraudModel:
    def __init__(self, model_path: str):
        bundle = load(model_path)
        self.model = bundle["model"]
        self.feature_columns = bundle["feature_columns"]
        self.explainer = shap.TreeExplainer(self.model)
        logger.info(f"Loaded fraud model from {model_path} with {len(self.feature_columns)} features")

    def _vector_to_row(self, fv: FeatureVector) -> pd.DataFrame:
        row = {
            "amount": fv.amount,
            "amount_zscore_30d": fv.amount_zscore_30d,
            "txn_count_last_1h": fv.txn_count_last_1h,
            "txn_count_last_24h": fv.txn_count_last_24h,
            "amount_sum_last_1h": fv.amount_sum_last_1h,
            "amount_sum_last_24h": fv.amount_sum_last_24h,
            "distinct_merchants_last_24h": fv.distinct_merchants_last_24h,
            "distinct_countries_last_24h": fv.distinct_countries_last_24h,
            "is_new_device": int(fv.is_new_device),
            "is_new_country": int(fv.is_new_country),
            "velocity_score": fv.velocity_score,
            "hour_of_day": fv.hour_of_day,
            "is_high_risk_mcc": int(fv.is_high_risk_mcc),
        }
        return pd.DataFrame([row])[self.feature_columns].astype(float)

    def score(self, fv: FeatureVector) -> tuple[float, dict[str, float]]:
        X = self._vector_to_row(fv)
        proba = float(self.model.predict_proba(X)[0, 1])

        shap_values = self.explainer.shap_values(X)
        contributions = dict(zip(self.feature_columns, np.array(shap_values[0]).round(4).tolist()))
        top_features = dict(
            sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        )
        return proba, top_features


@lru_cache(maxsize=1)
def get_model() -> FraudModel:
    return FraudModel(settings.model_path)
