.PHONY: help test test-cpu lint format cpp-test hygiene

PYTHON ?= python3
PYTEST ?= pytest
RUFF ?= ruff

help:
	@echo "FlashMimic developer targets:"
	@echo "  make test       Run full pytest suite"
	@echo "  make test-cpu   Run CPU-only pytest suite (CUDA_VISIBLE_DEVICES='')"
	@echo "  make hygiene    Run repository privacy & hygiene audit test"
	@echo "  make lint       Run ruff check"
	@echo "  make cpp-test   Build and run zero-dependency C++17 G1 adapter parity test"

test:
	$(PYTEST) -q

test-cpu:
	CUDA_VISIBLE_DEVICES='' $(PYTEST) -q -m "not cuda"

hygiene:
	$(PYTEST) -q tests/test_repo_hygiene.py

lint:
	$(RUFF) check src deploy tests .agents/skills/flashmimic/scripts

format:
	$(RUFF) format src deploy tests .agents/skills/flashmimic/scripts

cpp-test:
	g++ -std=c++17 -O2 -Wall -Wextra -Werror \
	  -Ideploy/unitree_rl_lab/include \
	  deploy/unitree_rl_lab/tests/test_controller_core.cpp \
	  -o /tmp/flashmimic_cpp_test
	/tmp/flashmimic_cpp_test
	rm -f /tmp/flashmimic_cpp_test
