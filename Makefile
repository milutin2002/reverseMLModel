# Usage: make <target> [MODEL="name1 name2"]   (no MODEL = every folder in models/)
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL ?=

.PHONY: capture overview info clean

capture:
	$(PYTHON) main.py capture $(MODEL)

overview:
	$(PYTHON) main.py overview $(MODEL)

info:
	$(PYTHON) main.py info $(MODEL)

# remove generated files (weights, intermediates, output, info.json) for MODEL or all
clean:
	@for d in $(if $(MODEL),$(addprefix models/,$(MODEL)),models/*); do \
		rm -rf $$d/weights $$d/intermediates $$d/output $$d/info.json; \
	done
