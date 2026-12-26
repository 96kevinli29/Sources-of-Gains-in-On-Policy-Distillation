PY ?= python3
.PHONY: verify
verify:
	mkdir -p generated/tables generated/figures
	$(PY) code_rev/gain_decomposition.py
	$(PY) code_rev/robustness_tables.py
	$(PY) code_rev/paired_budgets.py
	$(PY) code_rev/paired_converge.py
	$(PY) verify.py

