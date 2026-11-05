# ADR-0004: Tech stack and run model

- **Status:** Accepted
- **Depends on:** [ADR-0002](0002-document-chunk-model.md) (one shared index, sentence-span citations) and [ADR-0003](0003-evaluation-protocol.md) (systems, raw outputs, `make eval` / `make eval-live`), which this ADR amends (see [Amendment to ADR-0003](#amendment-to-adr-0003))

## Decision summary

| Area | Decision |
|---|---|
| Language | **Go** for the system and the evaluation pipeline. The existing Python scripts remain exploration tools only (fetch, peek, checks). |
| Search engine | **OpenSearch**: a single node with **one shard**, a pinned image tag, BM25 and k-NN in one index |
| Database | **None.** No Postgres. |
| Orchestration | **None.** No Temporal. Stage outputs that can resume after a stop take its place. |
| Caching | **No cache layer.** Raw outputs are the record, and they also make runs resumable. |
| Models | Behind small Go interfaces (`LLM`, `Embedder`, `Reranker`). The LLM client speaks the OpenAI-compatible chat API. Which models to use is left to the models ADR. |
| Interface | **CLI only:** `kb ingest`, `kb ask`, `kb eval` |
| Packaging | **Docker Compose** for OpenSearch, plus a **Makefile** for one-command entry points |

## Context

The brief does not prescribe a stack. Every component below is tied to a line in the brief, and anything the brief does not require is left out. The main requirements:

| # | Requirement | Brief |
|---|---|---|
| R1 | "One command must rerun the evaluation and rebuild the results from raw outputs" | Hard requirement 4 |
| R2 | "Provide the data selection, configurations, and artifacts needed to reproduce your claims" | Hard requirement 4 |
| R3 | README with "exact setup, ingestion, example API/CLI calls, and evaluation commands, dependencies, and expected runtime/cost" | Deliverable 4 |
| R4 | Ingestion and indexing of real sources; multi-document retrieval | Deliverable 1 |
| R5 | Fair comparisons: every system reads from the same index (ADR-0002) | Evaluation rigor |

The production stack named in the job description (Go, Temporal, OpenSearch, Postgres) is a secondary input. We adopt a component from it only when the assignment needs one anyway.

## Decisions and why

### 1. Go for the system and the evaluation

- **Why:** It is the stack we know best and the one the team uses in production. It produces one static binary, has fast and simple concurrency for parallel model calls, and its standard library covers HTTP, JSON and hashing.
- **Cost accepted:** Python has more ready-made RAG and evaluation libraries. We need none of them: the metrics (EM/F1, coverage, citation precision and recall, bootstrap, McNemar) are short, deterministic functions, and writing them ourselves keeps them easy to audit.
- **Python stays** only for the existing data-exploration scripts, which are not part of the system or the scored evaluation.

### 2. OpenSearch as the search engine

- **Why:** Ingestion and retrieval (R4) need lexical search (B1), vector search (B2) and hybrid search (B3), and OpenSearch provides all three in **one index**. That means every system queries exactly the same chunks (R5, ADR-0002 section 6) and we don't write our own BM25 or vector store.
- **One shard, single node:** BM25 scores depend on per-shard term statistics. One shard keeps scores deterministic and the same across machines, which reproducibility needs (R1).
- **Pinned image tag:** results must not change because a newer OpenSearch version changes default scoring.
- **Rejected alternatives:**
  - A hand-written in-memory BM25 plus a flat vector index: fewer dependencies, but it reimplements features the engine already has and tests them less.
  - A separate lexical engine and vector database: two stores, two copies of the chunks, and room for them to drift apart.

### 3. No Postgres

- **Why not:** Nothing in the assignment needs relational storage. Documents and chunks live in the OpenSearch index. Run results live in JSONL files that are committed to the repo (R1, R2). A database would add a service to set up, and its contents could not be committed as readable artifacts.

### 4. No Temporal; stage outputs that resume instead

- **The real need:** free-tier rate limits (ADR-0003 section 7) mean a full run will be cut off and resumed, possibly over several days.
- **Why not Temporal:** a workflow engine solves durable execution across services. Our pipeline is one process working through a list of questions. Resuming that only requires knowing which questions are already done.
- **Mechanism:**
  ```
  runs/<benchmark>/<system>-<config_hash>/<stage>.jsonl
  ```
  - Each stage (retrieve → generate → judge) appends one JSON line per question when that question finishes. On a rerun, questions already in the file are skipped.
  - `config_hash` is computed over everything that can change a result: model ids, prompt template versions, decoding parameters, chunk size, retrieval parameters and the subset id list. Changing any of them writes to a new directory, so stale and fresh results can't mix.
  - Stages are kept in separate files so that a later stage, for example the judge, can be rerun without paying for an earlier one again.
  - A crash can leave at most one half-written last line. It is ignored when the file is loaded and that question is rerun.
  - Only successful results are written. Rate-limit errors and timeouts are retried with backoff and never recorded as answers.

### 5. No cache layer

- **Why not:** the brief asks for results to be rebuilt "from raw outputs" (R1). It does not ask for the pipeline to be replayed. The resumable stage outputs already ensure no model call is paid for twice, so a separate cache would store the same responses a second time.
- **Embeddings and reranker scores:** these come from local, deterministic models, so they are recomputed (at ingest and query time) rather than stored.
- **What a reviewer can do:**
  - `make eval` rebuilds every metric and table from the committed raw outputs with **no API keys** (R1).
  - `make eval-live` regenerates the raw outputs with their own keys.
  - What they **cannot** do is replay the whole pipeline with no keys. The brief does not ask for this, and we accept the gap.
- **Runtime and cost (R3):** every model-call line records its token usage and latency, so the cost and runtime tables in the README come from the raw outputs.

### 6. Models behind small interfaces

- **Why:** the models ADR has not been decided yet, and free-tier limits may force a change of provider partway through. With `LLM`, `Embedder` and `Reranker` interfaces, a provider swap is a config change, not a code change. The LLM client uses the OpenAI-compatible chat API because most hosted and local providers accept it.
- **Not built:** a plugin system, provider auto-discovery, or routing across providers.

### 7. CLI only

- **Why:** the README must show "example API/CLI calls" (R3), and a CLI is enough to meet that.
  - `kb ingest` builds the index.
  - `kb ask "<question>"` prints a cited answer for the walkthrough.
  - `kb eval` runs a system over a subset and writes its stage outputs.
- **Not built:** an HTTP server. If one is needed later, it is a thin wrapper around the same function `kb ask` calls.

### 8. Docker Compose plus a Makefile

- **Why:** "exact setup" (R3) and "one command" (R1). Compose pins and starts OpenSearch. The Makefile gives the one-command entry points:

  | Target | Does |
  |---|---|
  | `make setup` | Start OpenSearch, fetch the datasets and verify their checksums |
  | `make ingest` | Chunk and index both corpora |
  | `make eval` | Rebuild all metrics and tables from the committed raw outputs (no API keys) |
  | `make eval-live` | Regenerate the raw outputs (needs API keys) |

- **Rejected alternative:** containerising the Go binary as well. A single `go build` is simpler, and a container would only make the setup steps harder to follow.

## Consequences

### Positive

- One external service (OpenSearch). Everything else is a Go binary and plain files.
- Every result is a readable, committed artifact that can be compared line by line (`diff`).
- Runs resume for free, and configuration changes can never silently reuse stale results.

### Negative and mitigations

| Risk | Mitigation |
|---|---|
| OpenSearch is heavy for a laptop | Single node, small heap set in Compose; corpus is about 30k chunks |
| No full pipeline replay without keys | Not required by the brief; `make eval` re-scores everything without keys |
| Raw outputs grow the repo | Only the final eval runs are committed; tuning runs stay local |
| Hand-written metrics could have bugs | Unit tests on small hand-computed cases for each metric |

## Amendment to ADR-0003

ADR-0003 says "every LLM response is cached, keyed by a hash of (model, prompt, parameters)". That is replaced by section 4: stage outputs that can resume, keyed by a config hash. Judge verdicts are stored in the judge stage output. The other reproducibility guarantees in ADR-0003 (temperature 0, `make eval` with no keys, `make eval-live`) are unchanged.

## Open questions

- Which embedding model and reranker to use, and whether they run locally; decided in the models ADR. If an API embedding model is chosen, how chunk embeddings are rebuilt needs to be revisited.
- The exact OpenSearch version to pin; chosen when the Compose file is written, as the newest stable release with hybrid search support.

## Anticipated challenges

| Question | Answer |
|---|---|
| "Your team runs Temporal and Postgres. Why not use them?" | Neither meets a requirement here. The pipeline is one process over a list of questions; resuming needs a record of what's done, which the JSONL outputs already are. Adding either would mean another service to run, and their state can't be committed. |
| "Why no cache? Isn't reproducibility the point?" | The brief asks for results rebuilt from raw outputs, and those are committed. A cache would store the same responses twice. |
| "Why one shard?" | BM25 statistics are per shard. With more shards, the same query can rank chunks differently depending on how documents were distributed. |
| "Why Go when RAG tooling is mostly Python?" | The metrics are small, deterministic functions we want to audit, and the system itself is HTTP calls plus a search engine. Go's concurrency makes parallel calls under rate limits simple. |
| "Why no HTTP API?" | The brief accepts API or CLI calls. A CLI meets it, and an HTTP handler would be a thin wrapper if one were needed. |
