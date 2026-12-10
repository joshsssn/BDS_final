.PHONY: help env venv install data seed test-db test-db-stop test lint format clean

VENV ?= .venv
# Windows (Git Bash) puts the virtualenv scripts in Scripts/ and usually has no python3.
ifeq ($(OS),Windows_NT)
VENV_BIN := $(VENV)/Scripts
PYTHON ?= python
else
VENV_BIN := $(VENV)/bin
PYTHON ?= python3
endif
PY := . $(VENV_BIN)/activate &&
DUCKDB_PATH ?= data/transfermarkt-datasets.duckdb
DUCKDB_URL ?= https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb
TEST_DB ?= scout-neo4j-test
LINT_DIRS := app scripts ml rag classifier eval space

help:
	@echo "Commands:"
	@echo "  make help           Show this help"
	@echo "  make env            Create .env from .env.example (never overwrites)"
	@echo "  make venv           Create the virtual environment ($(VENV))"
	@echo "  make install        Install requirements.txt into $(VENV)"
	@echo "  make data           Download the Transfermarkt DuckDB file into data/"
	@echo "  make seed           Load the data into the Neo4j of .env (scripts.seed_data)"
	@echo "  make test-db        Start the disposable test Neo4j on port 7688"
	@echo "  make test-db-stop   Stop the test Neo4j"
	@echo "  make test           Run pytest with coverage"
	@echo "  make lint           Run pylint (threshold 9.5)"
	@echo "  make format         Format the code with black"
	@echo "  make clean          Remove caches and temporary files"

env:
	@if [ ! -f .env ]; then cp .env.example .env; echo ".env created: fill in the values"; \
	else echo ".env already exists"; fi

venv:
	@if [ ! -d "$(VENV)" ]; then \
	    $(PYTHON) -m venv $(VENV); \
	    . $(VENV_BIN)/activate && python -m pip install --upgrade pip; \
	    echo "Environment $(VENV) created"; \
	else echo "$(VENV) already exists"; fi
	@echo "To activate it: source $(VENV_BIN)/activate"

install: venv
	@$(PY) pip install -r requirements.txt

data:
	@mkdir -p data
	@if [ -f "$(DUCKDB_PATH)" ]; then echo "$(DUCKDB_PATH) already exists"; \
	else curl -L --fail -o "$(DUCKDB_PATH)" "$(DUCKDB_URL)"; fi

seed:
	@$(PY) python -m scripts.seed_data

test-db:
	@if docker ps --format '{{.Names}}' | grep -q '^$(TEST_DB)$$'; then echo "$(TEST_DB) is already running"; \
	else docker run -d --rm --name $(TEST_DB) -p 7688:7687 \
	    -e NEO4J_AUTH=neo4j/testpassword \
	    -e NEO4J_PLUGINS='["graph-data-science"]' \
	    -e NEO4J_dbms_security_procedures_unrestricted='gds.*' \
	    neo4j:5 && echo "Test Neo4j starting on bolt://localhost:7688 (about 30 s)"; fi

test-db-stop:
	-docker stop $(TEST_DB)

test:
	@$(PY) pytest -q --cov=app --cov=rag --cov=classifier --cov=eval --cov=space --cov-report=term-missing --cov-report=xml

lint:
	@$(PY) pylint $(LINT_DIRS) --fail-under=9.5

format:
	@$(PY) black $(LINT_DIRS) tests -l 120

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} \; || true
	find . -type f -name "*.pyc" -delete || true
	rm -rf .pytest_cache htmlcov .coverage coverage.xml
