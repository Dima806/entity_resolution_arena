# entity_resolution_arena - uv-only. Every recipe runs through `uv run`.
# Pipeline: normalize -> block -> score pairs -> cluster into entities, measured vs planted truth.

SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

.PHONY: help setup sync lint format check typecheck test test-cov \
        deadcode conventions guardrails generate resolve notebooks run lab clean reset ci dev

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## First-time setup (install uv if missing, sync all extras, register the kernel)
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	uv sync --all-extras
	uv run python -m ipykernel install --user --name entity-resolution-arena
	@printf '\n✅ Ready. Run "make generate" then "make test".\n'

sync: ## Sync deps (all extras)
	uv sync --all-extras

lint: format check typecheck ## All linters (ruff format + ruff check + ty)

format: ## ruff format
	uv run ruff format src/ tests/ app/ tools/

check: ## ruff check (with --fix)
	uv run ruff check --fix src/ tests/ app/ tools/

typecheck: ## ty check
	uv run ty check src/

deadcode: ## Dead-code inventory (review, do not auto-delete)
	uv run vulture src app tools/vulture_whitelist.py --min-confidence 60 --sort-by-size

conventions: ## House + project checks (no em dashes, uv-only, notebooks 01-06, blocking-before-pairwise)
	uv run python tools/check_conventions.py

guardrails: deadcode conventions ## All mechanical guardrails

test: ## pytest
	uv run pytest

test-cov: ## pytest with coverage
	uv run pytest --cov=src --cov-report=term-missing

generate: ## Generate the planted-entity record set + ground truth to data/
	@mkdir -p data
	uv run python -m src.generate.corrupt

resolve: ## Run the full resolution pipeline and the arena
	@mkdir -p outputs/figures
	uv run python -m src.evaluation.comparison

notebooks: ## Execute all notebooks (4-minute timeout each)
	@for nb in notebooks/0*.ipynb; do \
		printf '▶ Executing %s ...\n' "$$nb"; \
		uv run jupyter nbconvert --to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=240 "$$nb" || exit 1; \
	done
	@printf '\n✅ All notebooks executed.\n'

run: ## Streamlit app
	uv run streamlit run app/streamlit_app.py --server.port 8501

lab: ## JupyterLab
	uv run jupyter lab --no-browser --port 8888

clean: ## Remove caches and build cruft (keeps data/ and outputs/)
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache htmlcov .coverage .pytest_cache .ruff_cache
	@printf '🧹 Cleaned.\n'

reset: clean ## Full reset (also removes the virtualenv)
	rm -rf .venv

ci: sync lint guardrails test ## Full CI gate (run before declaring a change done)

dev: lint test ## Fast inner loop
