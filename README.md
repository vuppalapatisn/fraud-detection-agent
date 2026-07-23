# Fraud Detection Agent

Real-time transaction anomaly scoring agent for the **AI-Enabled Digital Bank**
target-state architecture. Combines a supervised ML model (XGBoost), a
deterministic business-rules engine, a Redis-backed real-time feature store,
and a GenAI case-summarization assistant for fraud analysts.

> **Scope note:** this is a reference implementation for learning / prototyping
> the pattern, not a drop-in replacement for a certified vendor platform
> (Feedzai, Featurespace, Hawk AI, etc). For a production bank at scale, most
> institutions license a core transaction-scoring engine and build agents
> like the GenAI case-summarizer on top of it, rather than building the full
> scoring stack in-house. See the "when to build vs buy" note at the bottom.

## Architecture

```
                        ┌─────────────────────────┐
                        │   Channels / Core        │
                        │  (Card, ACH, UPI, Wire)   │
                        └────────────┬─────────────┘
                                     │  transaction event
                                     ▼
                        ┌─────────────────────────┐
                        │   Kafka: transactions.raw │
                        └────────────┬─────────────┘
                                     ▼
                        ┌─────────────────────────┐
                        │  Ingestion (consumer.py)  │
                        └────────────┬─────────────┘
                                     ▼
                 ┌───────────────────────────────────────┐
                 │  Feature Engineering                    │
                 │  (feature_engineering.py)                │
                 │  reads/writes rolling windows via Redis  │
                 │  (feature_store.py)                       │
                 └───────────────────┬───────────────────┘
                                     ▼
                 ┌───────────────────────────────────────┐
                 │  Model Scoring (predict.py)              │
                 │  XGBoost + SHAP explainability            │
                 └───────────────────┬───────────────────┘
                                     ▼
                 ┌───────────────────────────────────────┐
                 │  Rules Engine (rules_engine.py)          │
                 │  sanctioned countries, structuring,       │
                 │  velocity, hard compliance red-lines      │
                 └───────────────────┬───────────────────┘
                                     ▼
                 ┌───────────────────────────────────────┐
                 │  Decision Fusion (decision_service.py)   │
                 │  approve / review / decline               │
                 └───────────┬───────────────┬───────────┘
                              │               │
              (approve) ──────┘               └────── (review / decline)
                              │                             │
                              ▼                             ▼
              ┌───────────────────────┐     ┌───────────────────────────┐
              │ Kafka: decisions topic │     │  Case Management (Postgres)│
              │ -> core banking/switch │     │  + GenAI case summary       │
              └───────────────────────┘     │  (llm_summarizer.py)         │
                                             │  -> analyst review UI/API    │
                                             └───────────────────────────┘
```

A synchronous path (`POST /score`) is also available for channels that need
an inline decision (e.g. card authorization) rather than the async
Kafka-driven flow.

## Project layout

```
fraud-detection-agent/
├── src/
│   ├── config.py              # central settings (env-driven)
│   ├── schemas.py              # shared Pydantic contracts
│   ├── ingestion/
│   │   ├── producer.py          # synthetic transaction stream simulator
│   │   └── consumer.py          # Kafka consumer -> full scoring pipeline
│   ├── features/
│   │   ├── feature_store.py     # Redis rolling-window feature store
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── train.py             # trains XGBoost on synthetic labeled data
│   │   └── predict.py           # inference + SHAP explainability
│   ├── decision/
│   │   ├── rules_engine.py      # deterministic compliance rules
│   │   └── decision_service.py  # fuses model score + rules -> decision
│   ├── case_management/
│   │   ├── models.py            # SQLAlchemy FraudCase table
│   │   ├── database.py
│   │   ├── case_creator.py      # opens a case for review/decline outcomes
│   │   ├── llm_summarizer.py    # GenAI analyst-brief agent (Claude)
│   │   └── api.py               # case CRUD endpoints
│   └── api/
│       └── main.py              # FastAPI app (POST /score, /cases, /health)
├── tests/
│   ├── test_rules_engine.py
│   └── test_decision_service.py
├── scripts/
│   └── generate_sample_data.py
├── docker-compose.yml            # Kafka, Redis, Postgres, API, consumer
├── Dockerfile
├── requirements.txt
├── Makefile
└── .env.example
```

## Quickstart

### 1. Configure environment
```bash
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY if you want live GenAI case summaries
```

### 2. Start infrastructure (Kafka, Redis, Postgres)
```bash
docker-compose up -d zookeeper kafka redis postgres
```

### 3. Install dependencies and train the model
```bash
make install
make train        # trains on synthetic data, saves to models_store/
```

### 4. Run the API
```bash
make run-api       # http://localhost:8000/docs for interactive Swagger UI
```

### 5. Try a synchronous score (no Kafka needed)
```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
        "transaction_id": "txn_demo_1",
        "account_id": "acct_0001",
        "customer_id": "cust_0001",
        "amount": 12500.00,
        "channel": "card_not_present",
        "merchant_category": "crypto",
        "device_id": "dev_new_9999",
        "geo_country": "NG"
      }'
```

### 6. Run the full async pipeline
```bash
make run-consumer      # terminal 1: starts the Kafka consumer pipeline
make run-simulator     # terminal 2: streams synthetic transactions
```

### 7. Review flagged cases
```bash
curl http://localhost:8000/cases?status=open
```

### 8. Run tests
```bash
make test
```

## Key design decisions

- **Rules always win over the model for hard compliance triggers** (e.g.
  sanctioned countries) — auditors need a deterministic, explainable
  red-line that doesn't depend on model confidence.
- **SHAP explainability is computed at scoring time**, not after the fact,
  so every flagged case ships with "why" attached — required for analyst
  efficiency and regulatory defensibility.
- **The GenAI agent only summarizes; it never decides.** The approve/
  review/decline decision is fully deterministic and reproducible
  (model + rules), keeping the compliance-critical path auditable. The LLM
  sits downstream, turning a scored case into a plain-English brief for the
  human analyst.
- **Feature computation is O(1)/O(log n) against Redis** (sorted sets by
  timestamp) so the synchronous scoring path stays within a few
  milliseconds — critical for card-authorization-style use cases.
- **Graceful degradation**: if the Anthropic API is unavailable or unset,
  the system falls back to a templated summary rather than blocking the
  decision pipeline.

## When to build vs. buy (recap)

For a digital bank at meaningful scale, most institutions license a core
transaction-scoring engine (Feedzai, Featurespace, Hawk AI, NICE Actimize)
rather than building the full stack in-house, and layer a GenAI assistant
like the one in `llm_summarizer.py` on top for analyst support. Building the
scoring engine fully in-house (as this repo demonstrates) makes the most
sense when you have a dedicated fraud data science team and fraud typologies
not well covered by vendor platforms.

## Extending this for production

- Replace the synthetic training data in `train.py` with a real labeled
  historical dataset pulled from your Data Warehouse.
- Move model training/serving onto your ML platform (Databricks/SageMaker/
  Azure ML) and register models in MLflow instead of local joblib files.
- Replace Alembic-less `init_db()` with proper migrations.
- Add authentication/authorization (OAuth2/OIDC + RBAC) in front of the API,
  per the API Management & Security layer of the broader bank architecture.
- Add a graph-based feature (e.g. Neo4j) for mule-account / fraud-ring
  detection, which tabular models miss.
- Wire `decisions` topic consumers into the core banking / payments switch
  so declines/reviews block settlement in real time.
