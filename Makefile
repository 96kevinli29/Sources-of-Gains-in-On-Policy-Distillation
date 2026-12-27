PY ?= python3
.PHONY: verify overlap
verify:
	mkdir -p generated/tables generated/figures
	$(PY) code_rev/gain_decomposition.py
	$(PY) code_rev/robustness_tables.py
	$(PY) code_rev/paired_budgets.py
	$(PY) code_rev/paired_converge.py
	$(PY) code_rev/paired_intervals.py
	$(PY) code_rev/closure_budget.py
	$(PY) verify.py

overlap:
	$(PY) code_rev/overlap.py
