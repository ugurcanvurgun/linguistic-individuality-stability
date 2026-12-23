# Study 1 release package. Every target calls scripts/run_all.sh, which holds the order of the commands.
# `make dry-run` prints the full command order and needs no data.
RUN = scripts/run_all.sh

.PHONY: demo sample-data all setup tests data pilot_setup main followups topic figures audio dry-run
# Demo on the synthetic sample data (about 2 minutes on a laptop). Output: outputs_demo/. The numbers are NOT the paper's.
demo:
	.venv/bin/python src/run_demo.py
# Regenerate sample_data/ (fixed seed; the committed files are its output).
sample-data:
	.venv/bin/python scripts/make_sample_data.py
all:
	$(RUN) --groups setup,data,pilot_setup,main,followups,topic,figures
setup:
	$(RUN) --groups setup
tests:
	.venv/bin/python -m pytest -q -p no:cacheprovider
data:
	$(RUN) --groups data
pilot_setup:
	$(RUN) --groups pilot_setup
main:
	$(RUN) --groups main
followups:
	$(RUN) --groups followups
topic:
	$(RUN) --groups topic
figures:
	$(RUN) --groups figures
audio:
	$(RUN) --groups audio
dry-run:
	$(RUN) --dry-run --groups setup,data,pilot_setup,main,followups,topic,figures,audio
