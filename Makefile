# One-command entry points (ADR-0004 section 8, amended by ADR-0006).
PYTHON ?= python3.11
KB     := bin/kb

.PHONY: setup opensearch venv models datasets build ingest tune-chunks eval audit

## setup: start OpenSearch, create the driver venv, fetch and verify models and datasets
setup: opensearch venv models datasets build

opensearch:
	docker compose up -d
	@until curl -sf http://127.0.0.1:9200 >/dev/null; do sleep 2; done; echo "opensearch: up"

venv:
	@test -x .venv/bin/python || $(PYTHON) -m venv .venv
	.venv/bin/pip install -q --disable-pip-version-check -r driver/requirements.txt

models:
	scripts/fetch_models.sh

datasets:
	scripts/fetch_datasets.sh

build:
	go build -o $(KB) ./cmd/kb

## ingest: chunk, embed and index MultiHop-RAG at every grid size (ADR-0006 section 3)
ingest: build
	$(KB) ingest -bench mhr -chunks 128,256,320

## tune-chunks: B1-B3 retrieval on the MultiHop-RAG tuning split at every grid size, with both
## candidate rerankers for B3, then score (ADR-0007 sections 5 and 7; no API calls)
tune-chunks: build
	for c in 128 256 320; do for s in B1 B2; do \
	  $(KB) eval -system $$s -bench mhr -split tuning -chunk $$c || exit 1; done; \
	  for r in BAAI_bge-reranker-base BAAI_bge-reranker-large; do \
	  $(KB) eval -system B3 -bench mhr -split tuning -chunk $$c -reranker $$r || exit 1; done; done
	$(KB) score $$(ls -d runs/mhr/B[123]-*)

## eval: rebuild every reported number from the committed raw outputs (no API keys, no models):
## results/<benchmark>.md from the runs that results/<benchmark>_runs.json names (ADR-0004 section 8)
eval: build
	for f in results/*_runs.json; do $(KB) report $$f || exit 1; done

## audit: independent re-checks of the reported runs, sharing no code with kb (after make eval)
audit:
	python3 -I scripts/audit/audit_runs.py results/mhr_runs.json
