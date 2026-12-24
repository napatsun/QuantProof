# Works with GNU Make 3.81, the version that comes with macOS.
.DEFAULT_GOAL := help
.PHONY: help dev test lint install

UV_RUN := uv run --no-sync

help: ## Show this help
	@awk -F ':.*## ' '/^[a-z]+:.*## / { printf "  make %-8s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

dev: install ## Start Postgres, the API and web on 127.0.0.1 (Ctrl+C to stop)
	@$(UV_RUN) python scripts/dev.py

test: install ## Run all tests on a temporary Postgres and check the coverage limits
	@$(UV_RUN) python scripts/with_test_database.py pytest -m "not slow" --cov --cov-report=
	$(UV_RUN) coverage report --include='packages/quanttouchstone/*' --fail-under=90
	$(UV_RUN) coverage report --include='apps/api/*,pipelines/*' --fail-under=70
	pnpm --dir apps/web run test

lint: install ## Check format, types and import rules
	$(UV_RUN) ruff format --check .
	$(UV_RUN) ruff check .
	$(UV_RUN) mypy
	$(UV_RUN) lint-imports
	pnpm --dir apps/web run lint
	pnpm --dir apps/web run typecheck

install: ## Install the locked Python and Node packages
	@command -v uv >/dev/null || { echo "uv is not installed: https://docs.astral.sh/uv/"; exit 1; }
	@command -v pnpm >/dev/null || { echo "pnpm is not installed: https://pnpm.io/installation"; exit 1; }
	@uv sync --locked --all-packages --quiet
	@pnpm install --frozen-lockfile --silent
