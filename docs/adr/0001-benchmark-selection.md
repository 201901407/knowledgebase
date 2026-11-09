# ADR-0001: Benchmark selection

- **Status:** Accepted (amended: [scope of this submission](#amendment-scope-of-this-submission))
- **Evidence:** `scripts/fetch_datasets.sh`, `scripts/peek_datasets.py`, `scripts/check_datasets.py`, `data/checks/*_flags.jsonl`

## Decision

We evaluate on **two open benchmarks, reported separately and never blended into one score**:

1. **Primary: MultiHop-RAG** (Tang & Yang, COLM 2024). Used for the pass/fail claims: claim-level provenance, multi-document evidence, abstention, and gains in retrieval and citation quality.
2. **Secondary: MuSiQue-Ans v1.0, dev split** (Trivedi et al., TACL 2022), answerable questions only (amended by [ADR-0003](0003-evaluation-protocol.md#amendment-to-adr-0001): MuSiQue-Full's unanswerable twins are invalid in a pooled corpus). Used to show that the gains hold on a different corpus and question style, to measure answer accuracy on non-guessable answers, and to break results down by reasoning shape (hop type).

Both benchmarks run through the same system, baselines, LLM and context budget. The primary is built end to end first; the secondary is added once the primary pipeline is complete.

## Context

The system's core claims (assembling evidence from **at least two distinct source documents**, and **claim-level citations to specific source locations**) can only be measured on an open benchmark whose questions and gold labels exercise both. Because the comparisons must be convincing, labels have to be clean enough that real gains are bigger than the noise.

### Decision drivers

| # | Driver | Why it matters |
|---|---|---|
| D1 | Every question needs 2+ distinct documents, and gold labels prove it | A single-document question can't test multi-document context assembly |
| D2 | Gold evidence at passage or span level, so citations can be scored | Without located gold evidence, citation quality can't be measured |
| D3 | One shared corpus to retrieve from, not per-question passage sets | A context layer retrieves from a whole knowledge base, not a handed-over shortlist |
| D4 | Low label noise and few shortcuts | Real gains must be larger than label noise |
| D5 | Answers that can't be guessed, so answer accuracy separates systems | Guessable answers hide differences between systems |
| D6 | Realistic documents, so ingestion and chunking choices matter | Toy passages make ingestion decisions untestable |
| D7 | Pinned, licensed, reproducible data | Others must be able to rerun the evaluation on the same data |
| D8 | Unanswerable questions, to measure abstention | A grounded system must say when the evidence isn't there |

## Options considered

All four candidates were downloaded from official sources at pinned versions (see [Data provenance](#data-provenance)) and profiled with the scripts above.

| Benchmark | Fit | Main problem |
|---|---|---|
| **MultiHop-RAG** | D1, D2, D3, D6, D7, D8 | D5: about 52% of answers are yes/no, and many queries name both answer options |
| **MuSiQue** | D1 (after filtering), D4 for shortcuts, D5, D7 (D8 only in its original non-pooled setting; see ADR-0003) | D4 for label noise, D6: short single-paragraph documents |
| **FRAMES** (Google, 2024) | D1, D5 | D2/D7: gold evidence is links to *live* Wikipedia articles, with no passage labels and no pinned revision |
| **FanOutQA** (ACL 2024) | D1, D7 (pinned revision ids) | 88% of answers are {entity: value} dictionaries (hard to score); corpus is a separate Wikipedia snapshot download |
| HotpotQA / 2WikiMultiHopQA | Familiar | Known single-hop shortcuts; the distractor setting fails D3; heavily contaminated. Not profiled. |

Combining strategies considered:

- **One blended score across benchmarks.** Rejected: answer types and metrics differ, so any weighting is arbitrary.
- **Separate reports, same system.** Chosen. Each benchmark covers the other's weak drivers.
- **One mixed knowledge base holding both corpora.** Deferred to an optional robustness experiment. Cross-domain documents are easy distractors, so it adds little difficulty.

## Evidence

### MultiHop-RAG (2,556 queries, 609 news articles)

| Measure | Value |
|---|---|
| Query types | comparison 856, inference 816, temporal 583, null 301 |
| Distinct gold documents per non-null query | 2: 1,169 · 3: 774 · 4: 312 · fewer than 2: **0** |
| Gold evidence facts found verbatim in their article | **6,084 / 6,084**, so every fact maps to exact character offsets |
| Evidence URLs missing from the corpus | 0 |
| Article length (words) | median 1,298, p90 2,917, max 12,387 |
| Yes/no answers | 1,343 (52.5%), spelled `Yes` / `no` / `No` |
| Rule-based flags (any) | 10.3%, mostly by-design behaviour (see check notes below) |

### MuSiQue-Ans dev (2,417 questions; Full dev adds 2,417 unanswerable twins)

| Measure | Value |
|---|---|
| Hop types | 2hop 1,252 · 3hop1 568 · 4hop1 246 · 3hop2 192 · 4hop3 95 · 4hop2 64 |
| Fewer than 2 distinct gold titles | **54 (2.2%)**: these break D1 |
| Pooled corpus from all dev paragraphs | 21,100 unique paragraphs, median 72 words |
| Rule-based flags (any) | 19.4% overall; 3hop2 39.6%, 4hop2 37.5%, 4hop1 27.2%, 2hop and 3hop1 15.7% |
| Weak bridge-join flags | 328 (13.6%); in a hand review of 8, about 5 were real (wrong-entity joins) and 3 were false alarms (aliases, phrasing) |
| Distinct final sub-questions | **781** across 2,417 questions; 84% of questions share their final step with another |
| Most reused broken step | "about 400 years" (Nanjing as "capital of Yangzhou"), reused in 28 questions |
| Test split | No answers released, so the dev split is used |

The reuse of sub-questions means MuSiQue's label errors are **correlated**, and its effective sample size is much smaller than 2,417.

### Examples of label errors found

- `3hop1__358853_339990_54675`: Raven Creek is in Columbia County, *Pennsylvania*. The chain continues through Columbia County, *Oregon*, to Portland.
- `4hop2__161324_14670_8987_8974`: "Air Defense Artillery is a branch of *the Army*" (US Army) is joined to "*the Army* unprepared for the invasion of Czechoslovakia" (Yugoslav army).
- `3hop1__390673_228453_86925`: "Sazerac Company" (the manufacturer) is joined to a paragraph about the Sazerac *cocktail*.

## Consequences

### Positive

- Pass/fail claims rest on the benchmark that meets them cleanly: 100% multi-document and character-level verified evidence.
- Answer-accuracy claims rest on a benchmark where answers can't be guessed.
- Two document styles (long news articles, short Wikipedia paragraphs) check that ingestion and retrieval aren't tuned to one corpus.
- Abstention is measured on MultiHop-RAG's null queries (MuSiQue's unanswerable twins were dropped; see ADR-0003).

### Negative and mitigations

| Risk | Mitigation |
|---|---|
| MultiHop-RAG answers are guessable (yes/no, two named options) | Report a **majority-class / random-guess baseline**; lead with retrieval and citation metrics on this benchmark; normalise yes/no casing |
| MuSiQue label noise and correlated errors | Subset rules below; report noise estimates; **cluster bootstrap** confidence intervals by final sub-question; add a "label error" category to failure analysis |
| Contamination (Wikipedia from 2021; news from late 2023) | Closed-book baseline on both benchmarks measures it |
| MuSiQue pooled corpus differs from the original per-question setting | Document the pooling method; don't compare absolute scores with published distractor-setting numbers |
| Twice the API cost | Smaller subset per benchmark; resumable stage outputs so no call is paid for twice (ADR-0004) |
| Scope | Primary built first; the secondary is a loader plus a config |

### Subset rules this ADR commits to

The exact sizes and seeds are left to the evaluation-protocol ADR.

- MuSiQue: drop questions with fewer than 2 distinct gold titles; drop duplicate question texts; sample **at most one question per final sub-question**; stratify by hop type; answerable questions only (see ADR-0003).
- MultiHop-RAG: stratify by query type, keeping the null share.
- Exclusion rules are fixed and applied **before** any system runs, identically for every system. No question is dropped after its results are seen.

### Follow-up decisions

- **ADR-0002, document and chunk data model:** one schema for both corpora. A document is a news article or a MuSiQue title (its paragraphs grouped together); a chunk is a character span within it.
- **ADR-0003, evaluation protocol:** subset sizes and seeds, metrics, baselines, significance testing, and how label noise is handled.

## Data provenance

| Dataset | Source | Pinned version | License |
|---|---|---|---|
| MultiHop-RAG | Hugging Face `yixuantt/MultiHopRAG` (authors' upload, linked from GitHub `yixuantt/MultiHop-RAG`) | revision `71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82` | ODC-BY |
| MuSiQue v1.0 | Google Drive file `1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h`, as listed in GitHub `StonyBrookNLP/musique` | repo commit `922ac98f19a201998dbdae6d7f2887a5258dbdeb`; zip SHA-256 `98f839bf…e0cd` | CC BY 4.0 |
| FRAMES (profiled only) | Hugging Face `google/frames-benchmark` | revision `58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef` | Apache-2.0 |
| FanOutQA (profiled only) | GitHub `zhudotexe/fanoutqa` | commit `989f4c40d9deea1ecb0897d7a17a9c0fe20d5c33` | see `fanoutqa/data/LICENSE` |

Full checksums are in `scripts/datasets.sha256`. No code from any dataset source was executed.

## Amendment: scope of this submission

**Decision.** This submission reports results on MultiHop-RAG. MuSiQue stays fully set up and untouched, as the next benchmark to run.

**What is in place for MuSiQue:**
- the checksum-verified download at a pinned revision (`make datasets`);
- the loader, with one Wikipedia title as one document ([ADR-0002](0002-document-chunk-model.md)), and indexing of the pooled dev corpus (`kb ingest -bench musique`);
- the committed tuning (50) and evaluation (200) id lists, drawn by [ADR-0003](0003-evaluation-protocol.md) section 1.5;
- official exact-match and F1 scoring with answer aliases (ADR-0003 section 3.2);
- the generator-selection runs on its tuning split ([ADR-0005](0005-models-and-budget.md) section 2.5).

**Why MultiHop-RAG carries this submission's claims:**
- **It was chosen as the primary benchmark for exactly these claims** (Decision, item 1): multi-document evidence, claim-level provenance, abstention, and gains in retrieval and citation quality. Each is measured on it, against gold evidence for every answerable question.
- **The concern MuSiQue was added for is addressed on MultiHop-RAG directly.** Its second role was answer accuracy on answers that can't be guessed. The answer floors (F1, F2) and the closed-book baseline (B0) now measure how much of MultiHop-RAG's accuracy guessing and memory explain (ADR-0003 section 2). S scores 20.3 points above the majority-answer floor and 18.7 above the closed-book model.
- **Untouched, MuSiQue stays a clean transfer test.** No setting was chosen with it, and its evaluation split has never been run ([ADR-0006](0006-retrieval-models-and-runtime.md) section 6). A later run therefore tests transfer directly.

**What a MuSiQue run adds.** It tests whether the gain transfers to short encyclopedic paragraphs, and it reports S by hop type, including sequential (bridge) questions ([ADR-0008](0008-context-layer-method.md) section 4). The run needs the MuSiQue index (about 20,000 chunks), the B0, B3, S and C1 runs on its 200 evaluation questions (ADR-0005 section 4), and a MuSiQue run list for `kb report`.

## Open questions

- MuSiQue's true label-error rate: the hand review covered 8 items. A stratified review of 30–50 items would give an estimate within about ±8 points.
- Whether MultiHop-RAG's near-synonym labels ("Consistent", "Consistency", "Agreement") should be merged into canonical classes before scoring.
