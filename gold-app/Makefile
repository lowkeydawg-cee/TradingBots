.PHONY: install test lint typecheck check migrate seed backtest worker api health up down

PY ?= python3

install:            ## virtualenv install with dev tools
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest

lint:
	ruff check .

typecheck:
	mypy app

check: lint typecheck test

migrate:
	alembic upgrade head

seed:               ## made-up candles for offline trying (not real prices)
	$(PY) scripts/seed_demo_data.py

backtest:
	$(PY) scripts/run_backtest.py --granularity D

worker:
	$(PY) scripts/run_paper_worker.py

api:
	uvicorn app.main:app --host 127.0.0.1 --port 8000

health:
	$(PY) scripts/health_check.py

up:
	docker compose up -d --build

down:
	docker compose down
