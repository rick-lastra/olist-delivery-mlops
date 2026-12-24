.PHONY: install lint format test clean up down

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]"

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

test:
	pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache

up:
	docker compose up -d --build

down:
	docker compose down