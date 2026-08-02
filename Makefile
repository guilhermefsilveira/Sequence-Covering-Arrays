.PHONY: install test lint format clean

install:
	pip install -e ".[dev]"

test:
	pytest

test-fast:
	pytest tests/test_reference_verifier.py tests/test_known_instances.py -v

test-all:
	pytest --tb=short

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

smoke:
	scaforge construct --t 3 --k 4 --N 6 --algorithm greedy
	scaforge construct --t 2 --k 3 --N 2 --algorithm greedy

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; \
	find . -name "*.pyc" -delete 2>/dev/null; \
	rm -rf dist/ build/ *.egg-info/
