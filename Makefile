# Shortcuts so the README reproduce commands are real.
# make data  -> metadata + manifest only (a few MB, no image download)
# make test  -> split-leakage tests
# The baseline target is added when the embedding code exists,
# so the README never promises a command that does not run.

.PHONY: data test baseline

data:
	python3 src/download_metadata.py

test:
	python3 -m pytest tests/ -q

# baseline: embeddings + leave-one-compound-out evaluation
baseline:
	python3 src/baseline.py
