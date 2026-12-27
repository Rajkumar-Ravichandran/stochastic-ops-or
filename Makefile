.PHONY: check demo demo-shift install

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
