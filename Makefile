PYTHON ?= python3

.PHONY: run test bench

run:
	PYTHONPATH=src $(PYTHON) -m bondengine

test:
	PYTHONPATH=src $(PYTHON) -m pytest -v tests

bench:
	PYTHONPATH=src $(PYTHON) -m bondengine.bench
