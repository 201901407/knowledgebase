# ADR-0006: Retrieval models, model runtime and tuning scope

- **Status:** Accepted
- **Depends on:** [ADR-0002](0002-document-chunk-model.md) (chunks, searchable text, chunk-size grid), [ADR-0003](0003-evaluation-protocol.md) (tuning split, B2/B3), [ADR-0004](0004-tech-stack.md) (stack, stage outputs, `Embedder`/`Reranker` interfaces) and [ADR-0005](0005-models-and-budget.md) (tokenizer, chunk bounds), all of which this ADR amends
- **Evidence:** `scripts/chunkdump` (searchable chunk texts from the real chunker), `scripts/measure_model_inputs.py` (input-limit truncation), `scripts/measure_model_speed.py` (throughput)

## Decision summary

| Area | Decision |
|---|---|
| Embedding model | **`BAAI/bge-base-en-v1.5`** at revision `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`: 768 dimensions, CLS pooling, L2-normalised. Queries get the model card's retrieval instruction; chunks get none. |
| Reranker | **`BAAI/bge-reranker-base`** at revision `2cfc18c9415c912f9d8155881c133215df768a70`: a cross-encoder over (question, searchable chunk), one relevance logit. **Amended by [ADR-0007 section 7](0007-baselines-and-context-assembly.md#7-revisited-b3s-reranker): `BAAI/bge-reranker-large` at `55611d7bca2a7133960a6d3b71e083071bbfc312`, chosen by a tuning-set test.** |
| Weights | **safetensors only**, from the official BAAI repositories at the pinned revisions, checksum-verified. No pickle weights and no code from model repositories. |
| Runtime | A **native Python process** with pinned `torch==2.14.1` and `transformers==5.20.2`. It uses the Apple GPU when present, otherwise the CPU, always fp32. OpenSearch stays in Docker. |
| Model driver | The Python process is a **driver** with no logic: `kb` starts it as a child process and exchanges JSON lines over stdin and stdout. It only embeds and reranks the exact texts it is given. |
| Batching | Inputs are **sorted by token length** before batching |
| Stored outputs | **Chunk vectors are computed once per index build and stored** (local, not committed). Reranker scores are recorded in the retrieve stage output (committed with the runs). |
| Chunk-size grid | **{128, 256, 320}**: 320 replaces 512 (section 3) |
| Tuning scope | **Every setting is tuned on MultiHop-RAG tuning only.** MuSiQue is run once, with the frozen settings. |
| Oversized sentences | A single sentence longer than the target stays whole, as its own chunk |

## Context

### Decision drivers

| # | Driver | Why it matters |
|---|---|---|
| D1 | **A strong, recognisable B3** | S is judged against B3 (ADR-0003). A weak embedder or reranker would make any gain meaningless. |
| D2 | **Models read every token they are given** | If a model silently truncates its input, the chunk-size tuning measures truncation instead of chunk size |
| D3 | **Runs in reasonable time on a laptop** | Tuning repeats retrieval many times; a reviewer's rerun should be minutes, not hours |
| D4 | **Identical results on every rerun** | Paired comparisons need retrieval to be exactly repeatable (ADR-0004 D1) |
| D5 | **Nothing untrusted is executed** | Model files come from the internet; only data formats are loaded, never code |
| D6 | **Fewest moving parts** | Every extra service or runtime is setup for a reviewer (ADR-0004 D5) |

## 1. Models

### Decision

| | Embedding model | Reranker |
|---|---|---|
| Model | `BAAI/bge-base-en-v1.5` | `BAAI/bge-reranker-base` |
| Revision | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | `2cfc18c9415c912f9d8155881c133215df768a70` |
| Architecture | BERT, 109M parameters | XLM-RoBERTa, 278M parameters |
| Input | searchable text (ADR-0002 section 4); queries prefixed with `Represent this sentence for searching relevant passages: ` | question + searchable text as a pair, chunk side truncated if over the limit |
| Input limit | 512 tokens | 512 tokens for the pair |
| Output | CLS vector, L2-normalised (the repository's pooling and normalise config) | one logit; higher is more relevant |

### Why

- **Strong and well known (D1).** The BGE family is a standard open baseline for dense retrieval and reranking. The MultiHop-RAG paper's own retrieval baseline reranks with a BGE cross-encoder (`bge-reranker-large`), so B3 resembles the benchmark's published setup.
- **Small rather than large (D3).** On this hardware even the small embedder is a cost that matters (section 4). The large alternatives (`bge-m3`, `bge-reranker-v2-m3`, about 570M parameters each) would multiply every tuning and rerun step. Their one real advantage, an 8k-token input limit, is not needed once the chunk grid fits the 512-token limit (section 3).
- **The query instruction** is the model card's recommendation for short-query-to-passage retrieval; passages never get one.

**Rejected.**
- *`bge-m3` + `bge-reranker-v2-m3`:* no truncation at any size, but much slower. `bge-m3` also has no safetensors weights at a pinned revision, only pickle or ONNX.
- *OpenSearch's built-in model hosting (ML Commons):* limited to older MiniLM-class models, and the embedding happens inside the search engine, so it can't be inspected or timed separately.
- *A hosted embedding API:* adds a network dependency and rate limits to every retrieval step, for a part of the system that runs well locally.
- *The Hugging Face text-embeddings-inference container:* its official CPU image is published for `amd64` only, so on Apple Silicon it runs under emulation.

## 2. Weights and code: only data formats are loaded

### Decision

- Weights are downloaded from the official BAAI repositories at the pinned revisions, as `model.safetensors` only, and checked against the repository's published SHA-256.
- Model code comes from the pinned `transformers` release. Remote code from model repositories is never enabled.
- Tokenizers load from `tokenizer.json`, and configs from `config.json`.

### Why

- **Pickle weights can execute code when loaded (D5).** safetensors, JSON and tokenizer files are pure data.
- Pinned revisions and checksums mean the exact files can be fetched again later, and any change is detected.

## 3. Chunk-size grid: {128, 256, 320}

### Evidence

`scripts/measure_model_inputs.py`, over every searchable chunk (header + chunk text) produced by the real chunker. Values are the share of chunks that exceed the limit. For the reranker, the question side uses the benchmark's 95th-percentile question length (93 tokens for MultiHop-RAG, 38 for MuSiQue).

| Target | MultiHop-RAG, embedder | MultiHop-RAG, reranker | MuSiQue, embedder | MuSiQue, reranker |
|---|---|---|---|---|
| 128 | 0.00% | 0.01% | 0.00% | 0.01% |
| 256 | 0.00% | 0.02% | 0.00% | 0.02% |
| **320** | 0.02% | **0.81%** | 0.01% | 0.02% |
| 384 | 0.09% | 48.17% | 0.01% | 0.03% |
| 448 | 1.04% | 79.12% | 0.01% | 1.29% |
| 512 | 46.17% | 84.83% (139 tokens lost on average) | 0.13% | 3.38% |

The model tokenizers produce about 1.02× as many tokens as `o200k_base` on this text, so a target counted in `o200k_base` (ADR-0005) maps almost one-to-one.

### Decision

- **Rule, fixed before measuring:** the largest grid size is the largest target at which no more than **2%** of searchable chunks exceed either model's input limit, on either benchmark.
- **Result:** 320. The grid is **{128, 256, 320}**, replacing ADR-0002's {128, 256, 512}.

### Why

- **D2.** At 512 the reranker would never see the end of most MultiHop-RAG chunks. The chunk-size choice would then reward smaller chunks for a reason that has nothing to do with chunking.
- **The cost is narrower coverage of large chunks.** Our evidence budget is 2,048 tokens. A 512-token chunk leaves room for only about four chunks per question, and MultiHop-RAG questions need up to four articles. The 512 option was already the riskiest candidate (ADR-0005 section 1.2). That is stated as a limitation, not assumed away.

## 4. Runtime: native process, Apple GPU when available

### Evidence

`scripts/measure_model_speed.py` builds each model from its official `config.json` with random weights and times it on 320 real searchable chunks at the 256 target. Speed depends on the architecture, not on the weight values, so no weights were needed. Settings: batch 16, fp32, 10 threads. Results are items per second (MultiHop-RAG / MuSiQue).

| Where | Embedder, random order | Embedder, length-sorted | Reranker, random order | Reranker, length-sorted |
|---|---|---|---|---|
| Docker (Linux VM) CPU | 7.0 / 9.3 | 8.4 / 18.2 | 5.1 / 7.5 | 6.2 / 13.6 |
| Native CPU | 21.7 / 30.2 | 28.2 / 56.5 | 17.3 / 24.0 | 20.6 / 45.0 |
| Native Apple GPU | 44.2 / 59.4 | 56.5 / 114.0 | 33.1 / 44.9 | 38.5 / 82.5 |

A repeated Docker run of the embedder varied by about 25%. The gaps between setups are 3–7×, far larger.

The workload is one MultiHop-RAG index per grid size (14,210 + 6,608 + 5,195 chunks) and one MuSiQue index at the chosen size (about 20,000 chunks). Projected from the 256-target rates, embedding takes about **1.5 hours** for Docker CPU in random order, and about **10 minutes** native on the Apple GPU, length-sorted.

### Decision

- The embedding and reranking models run in a **native Python process**, in a venv created by `make setup` with pinned versions. It uses the Apple GPU (`mps`) when available, otherwise the CPU, and fp32 everywhere.
- Every batch is formed after **sorting inputs by token length**.
- OpenSearch remains the only container.

### Why

- **D3.** Docker on macOS is a Linux virtual machine that can't use Apple's matrix hardware or GPU. The same model runs 3× faster natively on the CPU and about 7× faster on the GPU. On a Linux machine, native and container CPU speeds are the same, so nothing is lost there.
- **Sorting by length** cuts the padding work done in each batch. It is free and doesn't change which text each model reads.
- **Python, not Go,** for this one process: PyTorch is the practical way to run these models on the Apple GPU and on CPU with one code path. The Go system talks to it through the existing `Embedder` and `Reranker` interfaces.

## 5. Stored vectors and scores

### Decision

- Chunk vectors are computed **once per index build** and stored next to the index. The build is keyed by a config hash over the corpus, chunk target, model ids and revisions, and library versions. Vectors are not committed; they are rebuilt by `make ingest`.
- The retrieve stage output (ADR-0004 section 4) records, per question, every candidate's BM25, dense, fused and reranker scores. It is committed with the runs.
- Query vectors are computed at query time. They are cheap: one short text per query.

### Why

- **D3.** Recomputing about 45,000 chunk vectors on every run would cost 10 minutes to over an hour. ADR-0004 chose to recompute because it assumed local models were cheap; the measurements show they aren't.
- **D4.** GPU and CPU arithmetic, and different batch groupings, change vectors in the last decimal places. That is enough to swap two nearly tied candidates. Storing the vectors makes every rerun on the same index identical. Committing the retrieve stage outputs means `make eval` reproduces every reported number on any machine without running a model.

## 6. Tuning scope: MultiHop-RAG only

### Decision

- Every tuned setting is chosen on the **MultiHop-RAG tuning split only**: chunk size, S's settings, and abstention and label mappings.
- **MuSiQue is run once**, on its eval split, with the frozen settings. (Amended: this submission reports MultiHop-RAG; MuSiQue's eval split stays untouched for that run, [ADR-0001](0001-benchmark-selection.md#amendment-scope-of-this-submission).)
- The MuSiQue tuning split (train) remains the record of the generator-selection experiment (ADR-0005 section 2) and is not used for retrieval or S.

### Why

- **A stronger second test.** If MuSiQue never influences a choice, a gain there can't come from fitting to MuSiQue. It is direct evidence that the method transfers to a different corpus and question style, which is MuSiQue's role (ADR-0001).
- **Chunk size barely matters on MuSiQue.** 94% of its documents are a single paragraph (ADR-0002 section 2). The measurements show the grid changes the MuSiQue chunk count by only 27,335 → 19,708.
- **D3.** A MuSiQue tuning index would have to pool the whole train file: about 82,000 chunks per grid size, more than three times the eval index. It would be the largest single cost in the pipeline and would serve 50 questions.
- **Cost accepted:** S may be slightly less well suited to MuSiQue than if it were tuned there. That makes the MuSiQue result conservative.

## 7. Oversized sentences stay whole

### Decision

A single sentence longer than the target becomes its own chunk, unsplit. This is an exception to ADR-0005's "maximum chunk size equals the target".

### Why

- Sentences are the citation unit (ADR-0002 section 3). Cutting one mid-sentence would produce citable spans that aren't sentences.
- **Measured frequency:** at the 256 target, 4 of 6,608 MultiHop-RAG chunks and 108 of 20,659 MuSiQue chunks exceed the target. 83 of these 112 contain at most two sentence-ending marks (flattened lists, tables and infobox text). The rest are passages the rule-based segmenter doesn't split (ADR-0002 section 3, accepted risk).
- The evidence budget is enforced on the assembled context regardless, so an oversized chunk can't exceed it.
- **Already-run experiment.** The generator-selection runs (ADR-0005 section 2.5) were built by this same chunker. 0 of 75 MultiHop-RAG and 2 of 50 MuSiQue tuning questions had an oversized chunk in context. Both generators saw identical contexts, so the paired comparison is unaffected.

## 8. The model driver

### Decision

- One Python file, the **driver**, with two operations:
  - `embed(texts)` returns L2-normalised vectors;
  - `rerank(question, texts)` returns one score per text.
- It loads the two pinned models once, at start-up.
- **No logic lives in the driver.** It receives the final input strings and returns numbers. Building the searchable text, the query instruction prefix, chunking, fusion, candidate depth, budgets and ids all stay in Go.
- The driver's only internal choices concern execution, and they don't change which text is read:
  - sorting inputs by length into batches of 16, returning results in input order;
  - truncating at each model's 512-token limit.
- **Protocol:** `kb` starts the driver as a child process and talks to it through JSON lines on stdin and stdout. Diagnostics go to stderr.
  - On start-up, the driver reports the model ids, revisions, library versions and device. `kb` puts these in the run config, so they are part of the config hash.
  - Each reply reports how many inputs were truncated, so the section 3 limit is checked on every run rather than assumed.
  - If the driver exits or replies with an error, the `kb` command fails. Nothing is retried silently.
- `kb` stops the driver when the command ends. There is nothing for anyone to start or keep running.

### Why

- **Proven components (D2, D4).** The driver uses the official tokenizers and the reference model code, with the speed and truncation behaviour measured in sections 3 and 4.
- **Every decision stays in one language.** Because the driver has no logic, auditing the system against the ADRs means auditing Go. The driver can be checked separately against its two operations.
- **A child process, not a server (D6).** There's no port, no extra service and nothing left running after a command, and its lifetime is that of the `kb` command that needs it.

**Rejected.**
- *Go-only inference through ONNX Runtime:* both models have official ONNX exports, but Go has no official tokenizer for either model. We would have to write or adopt WordPiece and SentencePiece-style tokenizers, then re-verify tokenisation, speed and GPU support from scratch. A slightly wrong tokenizer doesn't fail; it silently degrades every vector. The proven path avoids that whole class of error.
- *A local HTTP model server:* the same code plus a port and a service to start, check and stop, with no benefit for a single-user CLI.

## Amendment to ADR-0002

- Section 2, rule 6: the grid is **{128, 256, 320}** (section 3), and the size is chosen on the **MultiHop-RAG** tuning set (section 6).
- Section 2, rule 3: a single sentence over the target stays whole (section 7).
- Section 4: the searchable text is the header, a newline, then the chunk text.

## Amendment to ADR-0003

- Section 1.5: MuSiQue train is used only for the generator-selection experiment. MuSiQue is otherwise eval-only, run with settings frozen on MultiHop-RAG (section 6).

## Amendment to ADR-0004

- Section 1: Python also runs the embedding and reranking driver (sections 4 and 8). It sits behind the `Embedder` and `Reranker` interfaces and holds no logic. Nothing else in the system or the scoring is Python.
- Section 5: chunk vectors are stored per index build, and reranker scores are recorded in the retrieve stage output, instead of being recomputed (section 5).
- Section 8: `make setup` also creates the pinned venv and downloads and verifies the model weights. Compose still runs only OpenSearch.
- Open question resolved: the embedding model and reranker run locally.

## Amendment to ADR-0005

- Section 2.6, chunk bounds: the maximum equals the target, except for a single oversized sentence (section 7).
- Section 2.6, MuSiQue tuning documents: used only by the generator-selection experiment (section 6).
- Open question resolved: the embedding model and reranker (section 1).

## Consequences

- B3 uses a recognised embedder and reranker that read every token of every chunk at every grid size.
- A full index build takes minutes on a laptop GPU. Reruns reuse stored vectors, and `make eval` needs no models at all.
- A second runtime (Python) joins the system, limited to one process with two pinned libraries.
- MuSiQue becomes an untouched transfer test.
- **Scope limit:** both benchmarks are English multi-hop QA and the embedder is English-only. A non-English corpus would need a multilingual embedder and reranker (for example `bge-m3` and `bge-reranker-v2-m3`) and would re-open section 3's grid measurement.

## Open questions

- ~~The candidate depth for reranking and the hybrid fusion method~~: resolved in [ADR-0007](0007-baselines-and-context-assembly.md).
