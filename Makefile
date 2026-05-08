# evalforge — convenience targets.

.PHONY: dashboard test fast slow lint format

# Launch the Streamlit dashboard. Set EVALFORGE_RESULTS_JSONL to point
# at the results.jsonl produced by `evalforge run ...` (default
# ./results/results.jsonl).
dashboard:
	uv run streamlit run src/evalforge/reporting/dashboard.py

test fast:
	uv run pytest -m fast -q

slow:
	uv run pytest -m slow -q

lint:
	uv run ruff check src tests scripts

format:
	uv run ruff format src tests scripts
