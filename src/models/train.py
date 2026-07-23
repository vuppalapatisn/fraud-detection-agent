"""
Trains an XGBoost binary classifier on synthetic transaction features and
saves it (with feature name metadata) via joblib. In production this script
would pull labeled historical transactions (confirmed fraud vs. legitimate)
from the Data Warehouse and would be run inside your ML platform's training
pipeline (Databricks / SageMaker / Azure ML), with the resulting model
registered in MLflow.

Run: python -m src.models.train
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from src.config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_COLUMNS = [
    "amount",
    "amount_zscore_30d",
    "txn_count_last_1h",
    "txn_count_last_24h",
    "amount_sum_last_1h",
    "amount_sum_last_24h",
    "distinct_merchants_last_24h",
    "distinct_countries_last_24h",
    "is_new_device",
    "is_new_country",
    "velocity_score",
    "hour_of_day",
    "is_high_risk_mcc",
]


def _generate_synthetic_dataset(n_rows: int = 20000, fraud_rate: float = 0.03, seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic labeled dataset with a similar shape/statistics to
    what build_feature_vector() produces, so the demo model trains on
    something plausible. Replace with a real labeled dataset pull for
    production use.
    """
    rng = np.random.default_rng(seed)
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    legit = pd.DataFrame({
        "amount": rng.gamma(2.0, 60, n_legit),
        "amount_zscore_30d": rng.normal(0, 1, n_legit),
        "txn_count_last_1h": rng.poisson(0.3, n_legit),
        "txn_count_last_24h": rng.poisson(3, n_legit),
        "amount_sum_last_1h": rng.gamma(1.5, 50, n_legit),
        "amount_sum_last_24h": rng.gamma(2.0, 200, n_legit),
        "distinct_merchants_last_24h": rng.poisson(2, n_legit),
        "distinct_countries_last_24h": rng.poisson(0.2, n_legit),
        "is_new_device": rng.binomial(1, 0.03, n_legit),
        "is_new_country": rng.binomial(1, 0.02, n_legit),
        "velocity_score": rng.beta(2, 8, n_legit),
        "hour_of_day": rng.integers(0, 24, n_legit),
        "is_high_risk_mcc": rng.binomial(1, 0.04, n_legit),
        "label": 0,
    })

    fraud = pd.DataFrame({
        "amount": rng.gamma(3.0, 800, n_fraud),
        "amount_zscore_30d": rng.normal(4, 2, n_fraud),
        "txn_count_last_1h": rng.poisson(3, n_fraud),
        "txn_count_last_24h": rng.poisson(8, n_fraud),
        "amount_sum_last_1h": rng.gamma(2.5, 900, n_fraud),
        "amount_sum_last_24h": rng.gamma(3.0, 1500, n_fraud),
        "distinct_merchants_last_24h": rng.poisson(4, n_fraud),
        "distinct_countries_last_24h": rng.poisson(1.2, n_fraud),
        "is_new_device": rng.binomial(1, 0.6, n_fraud),
        "is_new_country": rng.binomial(1, 0.45, n_fraud),
        "velocity_score": rng.beta(6, 3, n_fraud),
        "hour_of_day": rng.integers(0, 24, n_fraud),
        "is_high_risk_mcc": rng.binomial(1, 0.35, n_fraud),
        "label": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def train_and_save():
    logger.info("Generating synthetic training dataset...")
    df = _generate_synthetic_dataset()

    X = df[FEATURE_COLUMNS].astype(float)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
    )

    logger.info("Training XGBoost classifier...")
    model.fit(X_train, y_train)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    logger.info(f"Validation ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, (y_pred_proba > 0.5).astype(int)))

    dump({"model": model, "feature_columns": FEATURE_COLUMNS}, settings.model_path)
    logger.info(f"Model saved to {settings.model_path}")


if __name__ == "__main__":
    train_and_save()
