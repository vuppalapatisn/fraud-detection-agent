"""
Central configuration for the Fraud Detection Agent.
Loads from environment variables / .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_transactions_topic: str = "transactions.raw"
    kafka_decisions_topic: str = "transactions.decisions"
    kafka_consumer_group: str = "fraud-detection-agent"

    # Redis feature store
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    feature_ttl_seconds: int = 86400

    # Postgres
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "fraud"
    postgres_password: str = "fraud_pw"
    postgres_db: str = "fraud_cases"

    # Model
    model_path: str = "models_store/fraud_xgb_model.joblib"
    model_threshold_review: float = 0.4
    model_threshold_decline: float = 0.8

    # LLM
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-6"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
