# One command to reproduce: make reproduce
# Python 3.11 or newer
PYTHON ?= python3

.venv: requirements.txt
	$(PYTHON) -m venv .venv && .venv/bin/pip install -q -r requirements.txt && touch .venv

test: .venv
	.venv/bin/ruff check . && .venv/bin/pytest -q

reproduce: test  ## trains and evaluates everything again
	rm -f results/predictions.json
	.venv/bin/python -m posttrain.run

report: .venv  ## recomputes every table from the saved answers, no model needed
	.venv/bin/python -m posttrain.report

.PHONY: test reproduce report
