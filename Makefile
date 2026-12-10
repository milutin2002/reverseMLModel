
# Usage: make <target> [MODEL="name1 name2"]   (no MODEL = every folder in models/)
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL ?=
PART ?=

.PHONY: parts export capture overview info fp16 clean

# PyTorch parts of build_model()'s model, to choose a PART
parts:
	$(PYTHON) main.py parts $(MODEL)

# models/<name>/build_model.py -> models/<name>/<name>.onnx (+ inputs/<name>.npz)
export:
	$(PYTHON) main.py export $(MODEL)

# every intermediate, or only those inside PART="model.22 model.0.conv"
capture:
	$(PYTHON) main.py capture $(MODEL) $(if $(PART),--part $(PART))

overview:
	$(PYTHON) main.py overview $(MODEL)

info:
	$(PYTHON) main.py info $(MODEL)

# models/<name>/<name>.onnx -> models/<name>_fp16/<name>_fp16.onnx
fp16:
	$(PYTHON) main.py fp16 $(MODEL)

# remove generated files (weights, intermediates, output, info.json) for MODEL or all
clean:
	@for d in $(if $(MODEL),$(addprefix models/,$(MODEL)),models/*); do \
		rm -rf $$d/weights $$d/intermediates $$d/output $$d/info.json; \
	done
