.PHONY: install train run-api run-consumer run-simulator test up down

install:
	pip install -r requirements.txt

train:
	python -m src.models.train

run-api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-consumer:
	python -m src.ingestion.consumer

run-simulator:
	python -m src.ingestion.producer

test:
	pytest -v

up:
	docker-compose up -d

down:
	docker-compose down -v
