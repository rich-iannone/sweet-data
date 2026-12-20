.PHONY: help install install-dev test test-cov lint format type-check clean build dev run evals evals-report docs docs-preview docs-recordings

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the package
	uv pip install -e .

install-dev: ## Install the package with development dependencies
	uv pip install -e ".[dev]"

test: ## Run tests
	pytest

test-cov: ## Run tests with coverage
	pytest --cov=sweet --cov-report=term-missing --cov-report=html

lint: ## Run linting
	ruff check sweet tests

lint-fix: ## Run linting with auto-fix
	ruff check --fix sweet tests

format: ## Format code
	ruff format sweet tests

format-check: ## Check code formatting
	ruff format --check sweet tests

quality: lint format-check ## Run all quality checks

clean: ## Clean up build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -delete
	find . -type f -name "*.pyc" -delete

build: clean ## Build the package
	uv build

dev: install-dev ## Set up development environment
	pre-commit install

run: ## Run the Sweet application
	python -m sweet

demo: ## Run with demo data
	python -m sweet --demo

# Development workflow targets
watch-test: ## Run tests in watch mode
	pytest-watch

# The docs site: Great Docs builds it, and Quarto 2 (`q2`) renders it, into docs/_site
GREAT_DOCS ?= great-docs
Q2 ?= q2

docs: ## Build the docs site (needs great-docs, and q2 on the path or in Q2)
	cd docs && GREAT_DOCS_QUARTO="$(Q2)" $(GREAT_DOCS) build

docs-preview: ## Serve the built docs site locally
	cd docs && $(GREAT_DOCS) preview

docs-recordings: ## Record the docs site's terminal recordings again (not the agent scenes)
	python -m tools.docs record

# CI/CD helpers
ci-test: ## Run tests for CI
	pytest --cov=sweet --cov-report=xml

# Agent evals (requires .env with API keys)
evals: ## Run agent evals (requires API keys in .env)
	pytest evals/ -v -m eval --no-header --tb=short

evals-cleaning: ## Run cleaning category evals only
	pytest evals/ -v -k "cleaning" --no-header --tb=short

evals-quick: ## Run a single eval for quick smoke test
	pytest evals/test_mcp_evals.py::test_mcp_scenario -v --no-header --tb=short -x

evals-report: ## Generate QMD report from latest JSON results
	python -m evals.report

ci-quality: ## Run quality checks for CI
	ruff check sweet tests
	ruff format --check sweet tests
