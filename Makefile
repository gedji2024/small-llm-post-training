# Second study: make reproduce. First study: make study1. Python 3.11 or newer and uv are needed.
PYTHON ?= 3.12
export TOOLS ?= $(CURDIR)/.tools
SEEDS ?= 0 1 2
REPEATS ?= 3
ADAPTER ?= artifacts/$(shell cat results/study2/served_model.txt)

.venv: requirements.txt
	uv venv -q --allow-existing --python $(PYTHON) .venv
	uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt && touch .venv

test: .venv
	.venv/bin/ruff check . && .venv/bin/pytest -q

serving-tools: .venv  ## vLLM for CPU, llama.cpp and the C++ load generator, with its tests
	bash scripts/setup_serving.sh

tune: .venv  ## chooses the DPO and GRPO settings on validation data
	.venv/bin/python -m posttrain.tune

reproduce: test serving-tools  ## trains, serves and measures everything again
	rm -f results/study2/predictions.json
	.venv/bin/python -m posttrain.study2 --seeds $(SEEDS)
	.venv/bin/python -m posttrain.serving --adapter $(ADAPTER) --repeats $(REPEATS)
	$(MAKE) report

report: .venv  ## recomputes every table from the saved answers, no model needed
	.venv/bin/python -m posttrain.report2

study1: test
	rm -f results/predictions.json
	.venv/bin/python -m posttrain.run

.PHONY: test serving-tools tune reproduce report study1
