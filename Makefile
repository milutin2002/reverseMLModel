
# Usage: make <target> [MODEL="name1 name2"]   (no MODEL = every folder in models/)
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL ?=
PART ?=
NPZ ?=
BATCH ?=
DEPTH ?=

.PHONY: parts export capture overview info fp16 mem draw clean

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

# info.json -> models/<name>/pipeline.dot (+ pipeline.svg if Graphviz is installed)
# DEPTH=2 splits each block into its submodules
draw:
	$(PYTHON) main.py draw $(MODEL) $(if $(DEPTH),--depth $(DEPTH))

# every .npz of MODEL (weights, inputs, intermediates) -> <file>_mem/<tensor>.mem
# or only one file: make mem NPZ=models/yolov8n/weights.npz   (BATCH=n also writes B<i>.<tensor>.mem)
mem:
	@set -e; for f in $(if $(NPZ),$(NPZ),$(shell find $(if $(MODEL),$(addprefix models/,$(MODEL)),models) -name '*.npz')); do \
		out=$${f%.npz}_mem; mkdir -p $$out; \
		echo "$$f -> $$out/"; \
		$(PYTHON) npz2mem.py $$f $$out $(if $(BATCH),--batch-size $(BATCH)); \
	done

# remove generated files (weights, intermediates, output, info.json) for MODEL or all
clean:
	@for d in $(if $(MODEL),$(addprefix models/,$(MODEL)),models/*); do \
		rm -rf $$d/weights $$d/weights.npz $$d/weights_mem $$d/intermediates $$d/output $$d/info.json $$d/pipeline.dot $$d/pipeline.svg; \
	done
