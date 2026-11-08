# ADR-0004: Tech stack and run model

- **Status:** Accepted (amended by [ADR-0005](0005-models-and-budget.md#amendment-to-adr-0004), [ADR-0006](0006-retrieval-models-and-runtime.md#amendment-to-adr-0004))
- **Depends on:** [ADR-0002](0002-document-chunk-model.md) (one shared index, sentence-span citations) and [ADR-0003](0003-evaluation-protocol.md) (systems, raw outputs, `make eval`; `make eval-live` dropped, section 8), which this ADR amends (see [Amendment to ADR-0003](#amendment-to-adr-0003))

## Decision summary

| Area | Decision |
|---|---|
| Language | **Go** for the system and the evaluation pipeline. The existing Python scripts remain exploration tools only (fetch, peek, checks). |
| Search engine | **OpenSearch**: a single node with **one shard**, a pinned image tag, BM25 and k-NN in one index |
| Database | **None.** No Postgres. |
| Orchestration | **None.** No Temporal. Stage outputs that can resume after a stop take its place. |
| Caching | **No cache layer.** Raw outputs are the record, and they also make runs resumable. |
| Models | Behind small Go interfaces (`LLM`, `Embedder`, `Reranker`). The LLM client speaks the OpenAI-compatible chat API. Which models to use is left to the models ADR. |
| Interface | **CLI:** `kb ingest`, `kb ask`, `kb eval` |
| Packaging | **Docker Compose** for OpenSearch, plus a **Makefile** for one-command entry points |

## Context

### Decision drivers

| # | Driver | Why it matters |
|---|---|---|
| D1 | **Deterministic results** | A gain between two systems only means something if rerunning either system gives the same numbers |
| D2 | **Every result is an inspectable artifact** | Claims in EVAL.md should trace to per-question outputs anyone can open, diff and re-score |
| D3 | **One index for every system** | Baselines and our system must differ only in method, never in which chunks they can see (ADR-0002 section 6) |
| D4 | **Survives interruption** | Rate limits will stop long runs partway; a resumed run must not redo or double-pay for finished work |
| D5 | **Few moving parts** | Each extra service is more setup for a reviewer and another source of drift between their run and ours |
| D6 | **Models are swappable** | Model choices may change with budget and rate limits; that should be a config change |

## Decisions and why

### 1. Go for the system and the evaluation

- **Why:** It produces one static binary, has fast and simple concurrency for parallel model calls under rate limits (D4), and its standard library covers HTTP, JSON and hashing.
- **Cost accepted:** Python has more ready-made RAG and evaluation libraries. We need none of them. The metrics (EM/F1, coverage, citation precision and recall, bootstrap, McNemar) are short, deterministic functions. Writing them ourselves keeps them easy to audit and unit test (D1, D2).
- **Python stays** only for the existing data-exploration scripts, which are not part of the system or the scored evaluation. (Amended by [ADR-0006](0006-retrieval-models-and-runtime.md#4-runtime-native-process-apple-gpu-when-available): Python also runs the embedding and reranking process.)

### 2. OpenSearch as the search engine

- **Why:** Lexical search (B1), vector search (B2) and hybrid search (B3) all run against **one index**. Every system queries exactly the same chunks (D3), and we don't maintain our own BM25 or vector store.
- **One shard, single node:** BM25 scores depend on per-shard term statistics. With several shards, the same query can rank chunks differently depending on how documents were distributed. One shard keeps scores deterministic across machines (D1).
- **Pinned image tag:** results must not change because a newer version changes default scoring (D1).
- **Rejected alternatives:**
  - A hand-written in-memory BM25 plus a flat vector index: fewer dependencies, but it reimplements features the engine already has and tests them less.
  - A separate lexical engine and vector database: two stores, two copies of the chunks, and room for them to drift apart (D3, D5).

### 3. No Postgres

- **Why not:** Nothing in this workload is relational. Documents and chunks live in the search index. Run results are append-only, per-question records, and JSONL files hold them naturally.
- **What a database would cost:** one more service (D5), and contents that can't be committed and compared as readable files (D2).
- **When to revisit:** once the context layer is a long-lived service with continuous ingestion, document metadata (versions, access rules, ingestion state) becomes relational and fits Postgres.

### 4. No Temporal; stage outputs that resume instead

- **The real need:** a full run will be cut off by rate limits and resumed, possibly over several days (D4).
- **Why not Temporal:** a workflow engine is built for durable execution across services, with timers, signals and long-lived state. Our pipeline is one process working through a fixed list of questions. Resuming it only requires knowing which questions are already done.
- **Mechanism:**
  ```
  runs/<benchmark>/<system>-<config_hash>/<stage>.jsonl
  ```
  - Each stage (retrieve → generate → judge) appends one JSON line per question when that question finishes. On a rerun, questions already in the file are skipped.
  - `config_hash` is computed over everything that can change a result: model ids, prompt template versions, decoding parameters, chunk size, retrieval parameters and the subset id list. Changing any of these writes to a new directory, so stale and fresh results can never mix.
  - Stages are separate files, so a later stage (for example, the judge) can be rerun without paying for an earlier one again.
  - **A stage with its own settings gets its own directory**, keyed by those settings plus the name of the directory it reads. S's split replies are in `plan-<hash>/plan.jsonl`, and S's retrieve config names that directory. B3's and S's answers are in `<system>-<hash>/generate.jsonl`, whose config holds the generator settings plus the retrieve directory's name. Changing the generator never reruns retrieval, and a new retrieval gives a new answer directory.
  - The answer stage rebuilds each context from the recorded ranked list and stops if the result differs from the recorded context. The generator therefore reads exactly the context that the context metrics scored.
  - A crash can leave at most one half-written last line. It is ignored on load, and that question is rerun.
  - Only successful results are written. Rate-limit errors and timeouts are retried with backoff and never recorded as answers. So are server errors, and the provider's own failures to parse the model's output (Groq returns these as a 400 with code `output_parse_failed`, or `json_validate_failed` when the reply breaks a requested JSON schema; a retry of the same request succeeds). The number of retries is bounded, and the run stops once it is reached.
- **When to revisit:** continuous, multi-step ingestion from live sources (fetch, parse, chunk, embed, index, each retried on its own) is a durable workflow problem, and Temporal fits it.

### 5. No cache layer

- **Why not:** the resumable stage outputs already ensure no model call is paid for twice (D4). A separate response cache would store the same responses a second time, with its own keying and invalidation to get right.
- ~~**Embeddings and reranker scores** come from local, deterministic models, so they are recomputed (at ingest and query time) rather than stored.~~ Superseded by [ADR-0006](0006-retrieval-models-and-runtime.md#5-stored-vectors-and-scores): measured embedding cost is high, so chunk vectors are stored per index build and reranker scores are recorded in the retrieve stage output.
- **What a reviewer can do:**
  - `make eval` rebuilds every metric and table from the committed raw outputs with **no API keys** (D2).
  - ~~`make eval-live` regenerates the raw outputs with their own keys.~~ Dropped (section 8): `kb eval` and `kb judge` regenerate any run, with the settings recorded in its `config.json`.
  - What they can't do is replay the whole pipeline without keys. We accept this, because the committed raw outputs already show exactly what every system retrieved, generated and cited.
- **Runtime and cost:** every model-call line records its token usage and latency, so the runtime and cost figures in the README come from the raw outputs.

### 6. Models behind small interfaces

- **Why:** the models aren't chosen yet, and rate limits may force a provider change partway through (D6). With `LLM`, `Embedder` and `Reranker` interfaces, a swap is a config change. The LLM client uses the OpenAI-compatible chat API, which most hosted and local providers accept.
- **Kept small:** one implementation per interface per provider we actually use. No plugin system or routing across providers.

### 7. CLI as the interface

- **Why:** every use we have (indexing, the walkthrough demo, eval runs) is a batch or one-shot command.
  - `kb ingest` builds the index.
  - `kb ask "<question>"` prints a cited answer. It runs S with exactly the evaluated settings (split prompt and rules, per-need retrieval and scoring, round-robin assembly, answer prompt, output gate), and prints each shown sentence with its sources' document id, character span and sentence text.
  - `kb eval` runs a system over a subset and writes its stage outputs.
- **HTTP later if useful:** `kb ask` calls a single `Answer(question)` function, so an HTTP handler would be a thin wrapper around it.

### 8. Docker Compose plus a Makefile

- **Why:** setup and evaluation should each be one command (D5). Compose pins and starts OpenSearch. The Makefile provides the entry points:

  | Target | Does |
  |---|---|
  | `make setup` | Start OpenSearch, fetch the datasets and verify their checksums |
  | `make ingest` | Chunk and index both corpora |
  | `make eval` | Rebuild all metrics and tables from the committed raw outputs (no API keys) |
  | ~~`make eval-live`~~ | ~~Regenerate the raw outputs (needs API keys)~~ Dropped (section 8) |
  | `make audit` | Re-check every reported number with independent code (amended, section 8) |

- **Rejected alternative:** also containerising the Go binary. A single `go build` is simpler and easier to follow.
- **Amended: one source of truth for reported numbers.**
  - `make eval` runs `kb report` on each benchmark's committed run list, `results/<benchmark>_runs.json`, which names the run directory behind every row. It writes `results/<benchmark>.md`.
  - Every number in EVAL.md is copied from that file. Every confidence interval comes from kb's paired bootstrap with its fixed seed, and S vs B3 accuracy also gets McNemar's test (ADR-0003 section 4).
  - The report checks each listed run's config (benchmark, split, system, context format and prompt version) and stops on a mismatch. A wrong or stale run therefore can't feed a table.
  - Judge runs are listed too, one per judged system plus the repeat pass (ADR-0003 section 3.4). The report checks each judged the listed answers with the current judge prompt, and that it holds exactly one verdict per shown answer that makes claims, with the same claims and citations as the shown answer rebuilt from the raw reply. It reads stored verdicts only, so `make eval` still needs no API keys.
  - Comparisons that ADR-0003 section 4 doesn't pre-declare (format history, gaps to the oracle) appear in a separate section marked descriptive.
  - **Why:** comparing runs one pair at a time, and scoring a glob of every run, mixed tuning, eval and superseded versions in one output. An explicit list makes every number traceable to its runs.
  - `make audit` reruns the independent checks in `scripts/audit/`, which share no code with kb.
  - **No `make eval-live` (amended).** The committed raw outputs record exactly what every model returned, so every reported number reproduces exactly from them, with no keys. That is a stronger guarantee than re-calling hosted models, whose replies can vary from call to call even at temperature 0. Regenerating a run stays available through `kb eval` and `kb judge`, with the settings recorded in its `config.json`, so a separate target would add no capability.
  - EVAL.md's charts are drawn by `scripts/charts.py` (Python standard library) from `results/<benchmark>.md`, so no number in a chart is typed by hand.

## Consequences

### Positive

- One external service (OpenSearch). Everything else is a Go binary and plain files.
- Every result is a readable, committed artifact that can be diffed line by line.
- Runs resume for free, and a configuration change can never silently reuse stale results.

### Negative and mitigations

| Risk | Mitigation |
|---|---|
| OpenSearch is heavy for a laptop | Single node with a small heap set in Compose; the corpus is about 30k chunks |
| No full pipeline replay without keys | Committed raw outputs show every retrieval, generation and citation; `make eval` re-scores all of them without keys |
| Raw outputs grow the repo | Only final eval runs are committed; tuning runs stay local |
| Hand-written metrics could have bugs | Unit tests on small, hand-computed cases for each metric |

## Amendment to ADR-0003

ADR-0003 says "every LLM response is cached, keyed by a hash of (model, prompt, parameters)". Section 4 above replaces that: stage outputs can resume after a stop and are keyed by a config hash. Judge verdicts are stored in the judge stage output. ADR-0003's other reproducibility guarantees (temperature 0, `make eval` without keys) are unchanged; `make eval-live` was later dropped (section 8).

## Open questions

- ~~Which embedding model and reranker to use, and whether they run locally~~: resolved in [ADR-0006](0006-retrieval-models-and-runtime.md) (local BGE models, native process).
- ~~The exact OpenSearch version to pin~~: resolved in [ADR-0007](0007-baselines-and-context-assembly.md) (3.8.0, pinned by digest; hybrid fusion happens in Go, so the engine's hybrid query isn't needed).
