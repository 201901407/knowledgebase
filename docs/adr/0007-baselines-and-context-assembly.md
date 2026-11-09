# ADR-0007: Baselines B1–B3, retrieval and context assembly

- **Status:** Accepted (section 3's reranker and the chunk-size result revised by the tuning-set test in section 7; section 4's context format amended to v2)
- **Depends on:** [ADR-0002](0002-document-chunk-model.md) (chunks, searchable text, coverage rule), [ADR-0003](0003-evaluation-protocol.md) (systems B1–B3, context metrics), [ADR-0004](0004-tech-stack.md) (OpenSearch, stage outputs), [ADR-0005](0005-models-and-budget.md) (evidence budget) and [ADR-0006](0006-retrieval-models-and-runtime.md) (models, driver, stored vectors, grid)

## Decision summary

| Area | Decision |
|---|---|
| Search engine | **OpenSearch 3.8.0**, pinned by digest: one node, one shard, no replicas, bound to localhost, security plugin off |
| Indexes | **One per benchmark and chunk target**, named by the index-build config hash |
| B1 (keyword) | BM25 top 50 over the searchable text: OpenSearch defaults (k1 = 1.2, b = 0.75), `english` analyser, `match` query |
| B2 (semantic) | **Exact** dense search, top 50: cosine over every chunk vector. No approximate (HNSW) graph is built. |
| B3 (hybrid + rerank) | The B1 and B2 lists merged **in Go** by **reciprocal rank fusion (k = 60)**; the top 50 are reranked by the cross-encoder |
| Context assembly | The same for B1–B3: chunks in final rank order, **skipping any chunk that doesn't fit and continuing**, up to the 2,048-token budget; each document's header shown and counted once (section 4, amended) |
| Ties | Every ranking breaks ties by chunk id (`<doc_id>#<ord>`), ascending |
| Recorded | The retrieve stage records, per question, every candidate's BM25, dense, fusion and reranker scores and ranks, the final ranked list, and the assembled context |
| Context metrics | All-evidence coverage (headline), evidence recall, Hits@10 and MRR@10, defined in section 5 |

## Context

ADR-0003 fixes what B1–B3 are. This ADR fixes how they run. Each choice follows standard practice unless a reason to deviate is stated. The two deviations are exact dense search and a token budget instead of a fixed top-k.

## 1. Search engine and indexes

### Decision

- `opensearchproject/opensearch:3.8.0@sha256:fafe3fc3587088674669235575aa166228c48bdb940294a8cdbbc1da75236a40`. The multi-arch index digest covers native arm64 and amd64 images.
- Single node, one shard, no replicas, a 1 GB heap, port 9200 on localhost only. The security plugin is disabled: the service holds public benchmark data and is not reachable from outside the machine.
- An index holds one benchmark at one chunk target. Fields: `chunk_id` (keyword), `doc_id` (keyword), `ord` (integer), `text` (the searchable text, `english` analyser) and `vector` (768-dimensional `knn_vector`, with `index.knn` off).
- The index name carries the index-build config hash (ADR-0006 section 5), so a changed corpus, chunk target or model can never be queried through a stale index.

### Why

- **3.8.0** is the newest release at least two weeks old; 3.9.0 was 11 days old when this was decided.
- **One shard** keeps BM25 statistics global and identical on every build.

## 2. B1 and B2

### Decision

- **B1:** a `match` query on `text`, top 50, sorted by score and then chunk id.
- **B2:** the question, prefixed with the embedder's query instruction (ADR-0006 section 1), is embedded by the driver. OpenSearch scores it against every chunk vector with the exact `knn_score` script (`cosinesimil`), and returns the top 50 sorted by score and then chunk id.

### Why

- **Exact, not approximate.** Exact search computes the true similarity to every chunk, so it is never less accurate than an approximate index. Approximate indexes exist to make search over millions of vectors fast, at the cost of occasionally missing true neighbours. Our indexes hold at most about 27,000 vectors, where exact search takes milliseconds. An approximate graph can also differ between builds, which would break identical reruns (ADR-0004 D1).
- **Defaults for BM25** match standard practice, and there are no extra settings to tune.

**When to revisit:** with millions of chunks, exact search becomes slow and an approximate index (HNSW) is the right tool.

## 3. B3

### Decision

1. Take B1's and B2's top-50 lists.
2. Fuse them in Go: `score(c) = Σ 1 / (60 + rank)` over the lists containing `c`, with ranks starting at 1.
3. Keep the top 50 by fused score (ties by chunk id).
4. Rerank those 50 with the cross-encoder on (question, searchable text), sorted by reranker score and then chunk id.

### Why

- **Reciprocal rank fusion with k = 60** is the standard hybrid merge: the default in Elasticsearch, OpenSearch and Azure AI Search. It needs no score normalisation between BM25 and cosine scales, and it adds no tuning knob.
- **Fusing in Go, not in OpenSearch's hybrid query.** B1 and B2 are exactly the two input queries, and Go then holds each candidate's individual scores to record (ADR-0006 section 5). OpenSearch's hybrid query only returns the fused score.
- **Rerank depth 50** is in the usual range (20–100; the MultiHop-RAG paper reranks 20). The budget holds about 8–10 chunks, so 50 leaves the reranker room to recover candidates the first stage ranked low.

## 4. Context assembly

### Decision

The ranked list is turned into context by `answer.Build`, the same assembly C1 uses:
- walk the list in rank order;
- add a chunk if it fits in what remains of the 2,048-token budget. Its cost is its text tokens, plus its document's header tokens when it is the first chunk taken from that document (amended, see below);
- otherwise skip it and continue with the next.

~~The context is shown in rank order.~~ **Amended:** each document is shown once, as its header followed by its chosen chunks in text order. Documents appear in the order their first chunk was taken.

### Why

- **A token budget, not a fixed top-k.** Frameworks often take the top 5 or so chunks. With a fixed count, a system with longer chunks would get more text. A shared token budget (ADR-0003 section 2.3) makes the comparison about which text is chosen, not how much.
- **Skip and continue** uses the whole budget, so no baseline is weakened by unused space.

### Header once per document (amended: context format v2)

The first format (v1) showed and counted the `title · source · date` header with every chunk. This change was decided on the tuning split, as "Revisiting knobs" below allows, after the first MultiHop-RAG eval run.

- **The problem:** in S's tuning contexts, headers took about a quarter of the 2,048-token budget. A context holds about 16 chunks from 6 documents, so the same header repeated roughly 10 times. A trace of S's missing gold facts on tuning showed the first stage almost always finds the gold document: 1 of 205 facts had its document in no search's top 50. The losses come from which chunks fit. Reranking deeper (50 instead of 20 per search) left coverage unchanged at 46.7%, because the budget is what binds.
- **Measured on tuning:** the recorded ranked lists were re-assembled with no new searches. The v1 rule reproduced every recorded context exactly. All-evidence coverage:

  | System | v1 | Header once (v2) | v2 − v1 (95% CI) | Header once + neighbouring chunks |
  |---|---|---|---|---|
  | S | 46.7% | 50.7% | +4.0 [0.0, +9.3] | 40.0% |
  | B3 | 30.7% | 33.3% | +2.7 [0.0, +6.7] | 32.0% |

  Header once fits about 3 more chunks into the same budget. It has no parameter to tune, and it applies to every system alike.
- **Neighbouring chunks (rejected):** also adding each chosen chunk's neighbours spends the budget on fewer documents (6.5 down to 4.4 for S) and lowers coverage. Multi-document questions need breadth more than surrounding text.
- **Text order within a document:** chosen chunks read as they do in the article, and adjacent chunks join into continuous text. Rank still sets the order of documents.
- **What stays the same:** the budget, the answer prompt text, citation handles (still one per sentence, numbered in display order), and the recorded chunk ids (still in the order taken).
- **Versioning:** `answer.ContextFormat` is in every retrieve config, and `answer.PromptVersion` (in every answer config) moves to `answer-v2`. A v2 run therefore never reuses a v1 directory. The v1 eval runs stay committed and are reported as the first eval run. Every final result, including the S ablations, is re-run in v2.

## 5. Context metrics

Gold spans and the coverage rule come from ADR-0002 section 6. A gold span is **covered** by a set of chunks when at least half of its characters (code points, ADR-0005 section 2.6) lie inside the union of those chunks.

| Metric | Definition | Over |
|---|---|---|
| **All-evidence coverage** | Share of questions where every gold document has at least one covered gold span in the assembled context | Answerable questions |
| Evidence recall | Mean, over questions, of the share of gold spans covered by the assembled context | Answerable questions |
| Hits@10 | Mean, over questions, of the share of gold spans covered by the top 10 chunks of the final ranked list | Answerable questions |
| MRR@10 | Mean of 1 / rank of the first chunk in the top 10 that by itself covers a gold span (0 if none) | Answerable questions |

- Coverage and recall measure the assembled context, which is what the generator sees.
- Hits@10 and MRR@10 measure the ranking before the budget is applied. They separate "ranked too low" from "never found".

### Chunk-size choice

ADR-0002 chooses the chunk target by B3's all-evidence coverage on the tuning set. With ADR-0006 that becomes: B3 over the MultiHop-RAG tuning split, at each of 128, 256 and 320 tokens.
- The target with the highest all-evidence coverage wins.
- **Ties** (which 75 answerable questions make likely) go to higher evidence recall, then to the smaller target. Smaller chunks give finer citations and cost less per reranked candidate.
- The rule is fixed before the runs. B1 and B2 are run at the same sizes and reported, but don't decide.

### Result: 256 tokens

`make tune-chunks` (runs under `runs/mhr/B{1,2,3}-*`, scored by `kb score`). 75 answerable tuning questions. All 9 runs were cross-checked by an independent re-implementation of the coverage rule and the fusion and ranking arithmetic, with no discrepancies.

| Target | B1 all-evidence | B2 all-evidence | **B3 all-evidence** | B3 evidence recall | B3 Hits@10 | B3 MRR@10 |
|---|---|---|---|---|---|---|
| 128 | 24.0% | 26.7% | 26.7% | 55.3% | 46.1% | 0.536 |
| **256** | 24.0% | 16.0% | **29.3%** | 52.9% | 57.0% | 0.596 |
| 320 | 20.0% | 9.3% | 21.3% | 50.3% | 57.6% | 0.613 |

- **Chosen: 256** with the base reranker. It has the highest B3 all-evidence coverage, so no tie-break was needed. *Superseded by section 7: with the large reranker, the choice is 128.*
- **The margin is small.** 256 beats 128 by 2 of 75 questions, well within noise at this size. The rule was fixed in advance, so the choice is reproducible rather than optimal.
- **What the numbers say about the baselines:**
  - Evidence recall is about twice all-evidence coverage. B3 usually finds *some* of a question's evidence but rarely *all* of it. That is the multi-document gap the context layer has to close.
  - Dense retrieval alone (B2) falls behind BM25 as chunks grow. MultiHop-RAG queries name sources, dates and entities, which keyword matching rewards.
  - The reranker improves ranking (MRR@10) more than it improves coverage.

## 7. Revisited: B3's reranker

### Question and rule (fixed before running)

Is B3 as strong as standard practice allows? The MultiHop-RAG paper's own baseline reranks with `bge-reranker-large`.
- B3 was re-run with `BAAI/bge-reranker-large` (revision `55611d7bca2a7133960a6d3b71e083071bbfc312`, safetensors, checksum-verified) at all three chunk sizes on the same tuning questions. Everything else was unchanged.
- **Rule:** adopt the large reranker if its best B3 all-evidence coverage beats the base reranker's best by any margin. A stronger baseline only makes S's comparison more conservative. On a tie or worse, keep the base reranker. If it is adopted, the chunk size is re-chosen by section 5's rule.

### Result

All six B3 runs were cross-checked by the independent re-implementation, with no discrepancies.

| Target | Reranker | All-evidence | Evidence recall | Hits@10 | MRR@10 | Time for 100 questions (Apple GPU) |
|---|---|---|---|---|---|---|
| 128 | base | 26.7% | 55.3% | 46.1% | 0.536 | about 1 min |
| **128** | **large** | **30.7%** | 58.6% | 51.1% | 0.643 | 5.1 min |
| 256 | base | 29.3% | 52.9% | 57.0% | 0.596 | about 2 min |
| 256 | large | 26.7% | 56.0% | 62.2% | 0.698 | 9.8 min |
| 320 | base | 21.3% | 50.3% | 57.6% | 0.613 | about 2 min |
| 320 | large | 25.3% | 53.8% | 60.7% | 0.722 | about 10 min |

### Decision

- **B3's reranker is `bge-reranker-large`** (30.7% vs 29.3% best coverage). This amends ADR-0006 section 1.
- **The chunk target is re-chosen as 128**: the large reranker's best size, by section 5's rule. It replaces the 256 result above.
- **What is solid and what is noise:**
  - The coverage margins (1 question between the two bests, 3 between 128 and 256 with the large reranker) are within noise at 75 questions. The rule settles them reproducibly.
  - The ranking gains are not noise. The large reranker improves evidence recall by 3.1–3.5 points and MRR@10 by 0.10–0.11 **at every chunk size**. It is the better reranker on the measures that don't hinge on a few questions.
- **Cost accepted:** reranking is about 5× slower. At the 128 target that is about 3 seconds per question on the Apple GPU. It is the same for B3 and every S variant that reranks.
- The input limit is unchanged: the large reranker uses the same tokenizer and 512-token limit, so ADR-0006 section 3's truncation measurement still holds. Measured truncation at 128 is 0%.

### Rerank depth 100 (tested, not adopted)

Reranking every fused candidate (depth 100) instead of the top 50 was tested on the tuning split by the same any-margin rule. It tied: 30.7% at 128 tokens both ways. It also took about 1.6× as long, so depth stays 50. With chunk size, reranker strength and rerank depth tested, B3's remaining misses are structural to single-query retrieval (ADR-0008).

## 6. What is recorded

`runs/<benchmark>/<system>-<config_hash>/retrieve.jsonl`, one line per question:
- every candidate's chunk id with its BM25 rank and score, dense rank and score, fused score and reranker score, where the system computed them;
- the final ranked list;
- the assembled context (chunk ids, sentence handles with code-point offsets, evidence tokens, whether any chunk was skipped);
- how many reranker inputs the driver truncated.

The config hash covers the system, split and split-list hash, chunk target, budget, tokenizer, index-build hash, model ids and revisions, the driver's reported library versions and device, the query instruction, and every parameter above. The chunk-size runs on the tuning set are committed, because they are the evidence for the chunk-size choice.

## Consequences

- B1–B3 are built entirely from standard components with standard settings, so the S vs B3 comparison is against recognised practice.
- Every retrieval result can be re-scored from its record, and every rerun of the same configuration returns the same lists.
- **Budget sensitivity (amended: a next step).** The main comparison stays at the 2,048-token budget (ADR-0005), the budget every system shares. ~~EVAL.md also reports all-evidence coverage at budgets from 1k to 12k tokens for B3 and S.~~ This submission reports the shared budget, and coverage at budgets from 1k to 12k tokens for B3 and S is listed in EVAL.md's next steps. It needs only re-assembly of the recorded ranked lists, with no new searches or model calls, so it can be added to `kb report` without re-running any system. It shows whether S's advantage holds when the budget is generous. On the tuning set B3 rises from 29.3% at 2,048 to 40.0% at 4,096 and 64.0% with all 50 reranked chunks, so many misses are search misses that no budget fixes.
- **Revisiting knobs.** If tuning-set results suggest that a setting here (depths, fusion, analyser, assembly order) is holding a baseline back, it may be changed. The change is decided on the tuning set only and recorded in an ADR. The eval set is never used to choose it.
