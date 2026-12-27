.PHONY: check demo demo-shift demo-quantile demo-scenario install

PY ?= .venv/bin/python

install:
	python3 -m venv .venv
	.venv/bin/pip install -e ".[dev]"

check:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests
	$(PY) -m pytest -q

demo:
	$(PY) -m staffing.cli --mc 500

demo-shift:
	$(PY) -m staffing.cli --mode compare --shift-lengths 4,6,8 --mc 200

demo-quantile:
	$(PY) -m staffing.cli --mode quantile-shift --shift-lengths 4,6,8 --planning-mc 1000 --coverage-quantile 0.95 --mc 500

demo-scenario:
	$(PY) -m staffing.cli --mode scenario-shift --shift-lengths 4,6,8 --planning-mc 200 --service-confidence 0.95 --max-shortage-hours-per-day 1 --mc 500
