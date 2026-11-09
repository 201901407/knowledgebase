# Design

This system is a knowledge base that works as a **context layer** for a language model. Given a question, it retrieves evidence from a document collection, assembles it into a context, and has the generator answer from that context alone. Every claim in the answer cites an exact sentence in a source document.

The hard part is assembling the context. A question that spans several documents has several **information needs**, and a single retrieval pass usually serves only one of them well. The design is built to solve this, while keeping every answer traceable and every result reproducible. Each decision is recorded, with alternatives and evidence, in an architecture decision record (ADR) under [`docs/adr/`](docs/adr/README.md).

## Scope of the knowledge base

- **Source material.** The knowledge base holds text documents with metadata: a title, a source and a date. The evaluated collection is MultiHop-RAG's 609 news articles from late 2023, from sources such as TechCrunch, The Verge and Sporting News. MuSiQue's Wikipedia paragraphs load into the same model ([ADR-0001](docs/adr/0001-benchmark-selection.md), [ADR-0002](docs/adr/0002-document-chunk-model.md)).
- **No file format is assumed.** A document is its text plus metadata. Supporting a new format (PDF, HTML, email) only needs a parser that produces that document. Everything downstream stays unchanged, because chunks and citations are character spans in the stored text.
- **Why this scope.** The problem under evaluation is assembling context across sources. Format parsing is independent of it, and the open benchmarks ship clean text. So the effort goes into retrieval, assembly and provenance, where it can be measured.

## Principles

1. **The LLM for language, rules for everything else, and rules check the LLM.** The LLM is used only to split a question into needs and to write the answer. Every other step is deterministic code. Rules validate the LLM's structured output and fall back to a safe default when it is unusable ([ADR-0008](docs/adr/0008-context-layer-method.md)).
2. **Every claim resolves to a character span.** Documents are stored unmodified. A citation identifies the exact sentence, and code rejects any citation to a sentence the model wasn't shown ([ADR-0002](docs/adr/0002-document-chunk-model.md)).
3. **Raw outputs are the record.** Each stage writes its full output: candidates with scores and ranks, assembled contexts, raw LLM replies. All metrics are recomputed from these records, and an independent audit re-derives them ([ADR-0004](docs/adr/0004-tech-stack.md)).
4. **Few moving parts.** One Go binary, one search engine, plain files. No database, workflow engine or cache layer ([ADR-0004](docs/adr/0004-tech-stack.md)).

## Pipeline

```mermaid
flowchart TD
    Q["Question"] --> SPLIT["1. Split into information needs<br/><i>one short LLM call</i>"]
    SPLIT --> CHECK["2. Validate the split<br/><i>cap at 4 needs, drop duplicates,<br/>anchor check restores dropped quoted phrases, sources, dates,<br/>keep the original question as an extra query</i>"]
    CHECK --> N1["Need 1"] & N2["Need 2"] & NQ["Original question"]
    N1 & N2 & NQ --> RET["3. Retrieve per query<br/><i>BM25 top 50 + dense top 50 → RRF<br/>→ cross-encoder reranks top 20 against that query</i>"]
    RET --> RR["4. Round-robin assembly<br/><i>each need's best chunk in turn,<br/>up to the 2,048-token budget</i>"]
    RR --> GEN["5. Generate<br/><i>answer from the context only,<br/>citing sentence handles [S1], [S2], …</i>"]
    GEN --> GATE["6. Output gate<br/><i>resolve each handle to a character span;<br/>drop sentences without a valid citation</i>"]
    GATE --> OUT["Answer with cited sources"]
```

**An example.** One evaluation question asks about a Sporting News article on a boxing match *and* a Zee Business article on a cricket final. S splits it into one need per article, plus the original question. Each need gets its own retrieval, so the boxing article isn't outranked by the many cricket chunks, and round-robin assembly gives both needs space in the budget. The generator answers with citations, and the output gate verifies them. The single-query baseline filled its whole context with cricket chunks and abstained ([EVAL.md](EVAL.md)).

## Components

### Documents, chunks and spans

Documents are split into **chunks of about 128 tokens**. Chunking is paragraph-aware: whole paragraphs are packed together, and long paragraphs are split only at sentence boundaries. Chunks never overlap or cross documents. The size was chosen on the tuning split from 128, 256 and 320 ([ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).

Every chunk and sentence is a character span `[start, end)` in the original text, in Unicode code points. So a citation is a span, gold evidence maps to spans the same way, and all-evidence coverage is an exact span-overlap check. Each chunk is indexed with a contextual header (*title · source · date*), so a query such as "the TechCrunch article" can match it. The header helps retrieval but is not citable ([ADR-0002](docs/adr/0002-document-chunk-model.md)).

### Retrieval

All systems share one **OpenSearch** index with BM25 and dense vectors from **`bge-base-en-v1.5`**. The two result lists are fused by reciprocal rank fusion (k = 60) in Go, and the top candidates are reranked by the cross-encoder **`bge-reranker-large`** ([ADR-0006](docs/adr/0006-retrieval-models-and-runtime.md), [ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).

Retrieval is deterministic. Dense retrieval is **exact k-NN** over all 14,210 chunk vectors, with no approximate index. One shard and tie-breaking by chunk id give a stable order. The embedder and reranker run at pinned revisions with checksum-verified weights, in a logic-free Python process that Go drives over JSON lines. On the same machine, a fresh clone's build reproduced the chunk vectors byte for byte.

This pipeline, run once with the whole question, is the baseline **B3**. S reuses it unchanged for each need's query, so any gain comes from what S adds, not from a different retrieval setup.

### The context layer (S)

S changes three things about how the baseline builds its context ([ADR-0008](docs/adr/0008-context-layer-method.md)).

**1. Split the question into information needs.** One short LLM call returns one to four focused queries as JSON. Rules remove duplicates and cap the list at four. An **anchor check** restores any quoted phrase, named source or date the split dropped, as an extra rule-based need. The original question is always kept as one more query. If the reply can't be parsed, S falls back to the original question alone, which is exactly the baseline's retrieval.

**2. Per-need retrieval and reranking.** Each query runs the baseline pipeline, and the cross-encoder scores each chunk against the query that retrieved it, not against the whole question. A chunk that fully answers one need then scores high, instead of looking only partly relevant to a multi-part question. Reranking the top 20 per query was enough: on the tuning split, depth 50 completed the evidence for no additional questions, at 2.5 times the cost.

**3. Round-robin assembly.** The context is filled in turns: each need's best chunk, then each need's second best, and so on, with the original question last. Reranker scores from different queries aren't comparable, because one strongly matching query scores high on everything it retrieves. Merging by score would let that need take over the context. Round-robin guarantees every need a share of the 2,048-token budget.

**Single pass, by design.** S retrieves once per need, with no coverage check and no re-retrieval. A second pass would need a tuned threshold and would hide where evidence was lost. With one pass, every missing gold fact is attributed to one step: the split, the retrieval or the budget ([Failure modes](#failure-modes)).

### Generation and provenance

Every system uses the same generator (`openai/gpt-oss-20b`, temperature 0, fixed seed), the same answer prompt and the same 2,048-token evidence budget, counted with the generator's tokenizer (`o200k_base`). In the shared context format, each document appears once with its header, followed by its chunks in text order, with every sentence numbered (`[S1]`, `[S2]`, …).

The generator returns a short answer and an explanation whose sentences cite those handles. The provenance check then runs in code:
1. **Resolve.** Each handle maps to a document id and the sentence's exact character span.
2. **Reject.** A handle that wasn't in the context is an invalid citation.
3. **Gate.** Any explanation sentence without a valid citation is removed before the answer is shown. If nothing sourced remains, the answer becomes "Insufficient information." ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 3.6).

So every sentence the user sees has a source, and a short answer is shown only with at least one cited sentence. Abstention is a first-class outcome, scored as correct on null questions.

## Run records and reproducibility

Each `kb` stage writes one JSON line per question into a run directory named by a hash of every setting that affects its output, including the system and the question list. Rerunning with the same settings reuses that directory: questions already recorded are skipped, so an interrupted run resumes and no model call is paid for twice. Changing any setting gives a new hash and a new directory, so results from different settings never mix. All raw outputs are committed under `runs/`: every candidate with its scores and ranks, every assembled context and every raw LLM reply. Scoring always re-parses the raw replies, so the output gate is applied the same way every time. `make eval` rebuilds [`results/mhr.md`](results/mhr.md) from the runs named in [`results/mhr_runs.json`](results/mhr_runs.json), after checking each run's configuration, and `make audit` re-derives every number with independent Python code. A fresh clone reproduces the results byte for byte, without API keys or models ([ADR-0004](docs/adr/0004-tech-stack.md)).

## Trade-offs

When goals conflicted, the decisions followed one order of priority: **provenance first, then a fair and attributable comparison, then evidence coverage, then cost.** Each trade-off below names the alternative, the evidence that decided it, and when we would revisit it.

**Provenance over fluency: the output gate is code, not an instruction.** The first answer prompts asked the generator to cite every sentence, and two prompt revisions made provenance worse: the generator wrote more closing "Thus… / Both…" sentences, still without handles ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 3.6). So the gate removes any sentence without a valid citation before it is shown. It removes 12.1% of S's sentences and changes accuracy by only 0.7 points (75.7% to 75.0%). A slightly shorter answer in which every sentence traces to a source is the right trade for a context layer.

**Decompose up front, rather than search once or iterate.** A single query is cheapest, but one need dominates it: the baseline assembles the complete evidence for only 40.4% of answerable questions. Iterative retrieval (IRCoT-style) handles questions whose needs depend on each other, but it adds an LLM call per hop and a stopping rule to tune. MultiHop-RAG's questions are mostly parallel ("what did source A report, and what did source B report?"), so one up-front split captures most of the gain for one short call: about 250 input and 110 output tokens, 0.22 seconds at the median. Coverage rises to 55.1%. Sequential questions are where iteration pays off, and MuSiQue is set up to measure that next.

**One pass, so every miss has an owner.** A coverage check followed by re-retrieval could recover some evidence. But it needs a reranker-score threshold to decide that a need went unfound, which is one more tuned setting, and a second search would hide which step lost the evidence. With one pass, each of the 182 gold facts not yet in S's contexts is attributed to the split, the retrieval or the budget. That attribution is what points to the next step: 69% sit in articles a need already targeted.

**Every need gets a share, even if a strong need could use more.** Merging all candidates by reranker score would give the context to whichever query scores highest, because scores from different queries aren't comparable. Round-robin assembly guarantees each need its turns, at the price of sometimes giving a slot to a weaker candidate. The ablation shows the trade pays: merging by score loses 7.2 points of coverage.

**Per-need reranking, judged by the context it builds.** Scoring each chunk against its own need, rather than against the full question, adds 5.3 points of all-evidence coverage. End to end, the full-question variant answered 4.0 points more questions correctly, within the range of chance, and from less complete evidence. Coverage is the pre-registered measure of the context layer, and S's configuration and this ablation were fixed before the evaluation run, so S is reported as configured. Both variants beat the baseline by a wide margin ([EVAL.md](EVAL.md), ablations).

**Fairness over S's own score.** Every system gets the same 2,048-token budget, the same generator, prompt and index. The chunk size (128) was chosen on the tuning split for the baseline's best coverage, not S's, and the baseline uses the larger reranker because it scored better. A larger budget for S would likely raise its coverage, since 24% of its remaining facts were ranked by a query but beyond that query's share. It would also blur what the context layer itself adds.

**Spend compute where it measurably helps.** S reranks the top 20 per query, about 1.4 times the baseline's reranking. Depth 50 completed the evidence for no additional questions on the tuning split, at 2.5 times the cost, so it wasn't adopted.

**Exact reproducibility over scale.** Dense retrieval is exact k-NN on one shard, with ties broken by chunk id, so rankings are identical on every run. The hosted generator can vary between calls even at temperature 0, so the committed raw replies, not a re-run, are the record. Exact search grows linearly with the corpus. That is fast at 14,210 chunks; a much larger corpus would move to an approximate index after measuring its effect on coverage.

**Few moving parts over a service.** One Go binary, one search engine and plain files make every output an inspectable, diffable artifact, and resuming a run needs no workflow engine ([ADR-0004](docs/adr/0004-tech-stack.md)). The cost is that `kb ask` loads the models on each call, about 10 seconds. A long-lived server around `Answer(question)` removes it (next steps).

## Failure modes

For each known failure, the design either detects it and falls back to a safe default, or measures it in every run. Counts are from the 300-question evaluation split.

**Context layer.** S assembles the complete evidence for 55.1% of the 265 answerable questions. Across all of them, 182 gold facts are not yet in its contexts. Because S retrieves in a single pass, each is attributed to exactly one step ([ADR-0008](docs/adr/0008-context-layer-method.md) section 3).

| Failure | How the design handles it | Evaluation split |
|---|---|---|
| The split reply is unparseable or empty | Falls back to the original question alone, the baseline's retrieval | 1 of 300 questions |
| The split drops a quoted phrase, named source or date | The anchor check adds a rule-based need that restores it | Rule need added for 72 of 300 |
| The split misses a part of the question | The original question is always kept as a query | 13 of the 182 facts (7%) |
| A need names the fact's article, but the fact's chunk isn't in any query's top 20 | Recorded per fact, with every candidate's scores and ranks | 126 of 182 (69%); the main next step |
| The chunk is ranked, but below its query's share of the budget | Round-robin guarantees every need its turns | 43 of 182 (24%) |
| One need depends on another's answer (sequential question) | The original question still retrieves for the whole question | Almost none in MultiHop-RAG; iterative retrieval is the extension |

**Generation.**

| Failure | How the design handles it | Evaluation split, S |
|---|---|---|
| A sentence cites a handle not in the context, or has no citation | The output gate removes it; with nothing sourced left, the answer abstains | 65 of 537 sentences removed (12.1%); 3 answers shown as abstentions |
| A sentence cites a real sentence but claims more than it says | The gate checks citations, not support, so the citation judge measures this. The judge is validated against hand labels (κ 0.60–0.68) | Citation recall 70.2% (baseline 68.1%, oracle 81.3%); a claim-level support check is a next step |
| The generator declines an answerable question | Scored as wrong; more complete evidence is the main remedy | 9.4% of answerable questions, against 20.4% for the baseline |
| The generator answers a null question | The prompt asks for "Insufficient information." when evidence is insufficient | 1 of 35 null questions |

**Operations.**

| Failure | How the design handles it |
|---|---|
| Rate limits, timeouts, server errors, or provider parse failures (`output_parse_failed`, `json_validate_failed`) | Retried with backoff a bounded number of times, and never recorded as answers. When the bound is reached, the run stops |
| An interrupted run | Each question's line is written when it finishes. A half-written last line is ignored, and the run resumes where it stopped |
| The context changes between retrieval and answering | The answer stage rebuilds each context from the recorded ranked list, and stops on any mismatch |
| A run from a different configuration is reported | Run directories are keyed by a configuration hash, and `kb report` checks each listed run's configuration and stops on a mismatch |
| A hosted model's reply changes between calls | Raw replies are committed and re-parsed, and every number comes from them. A live `kb ask` can differ from the recorded run on close cases |
| The model driver fails | The command stops with the driver's error output, and nothing partial is recorded for that question |

## Scope and next steps

- **Sequential information needs.** S identifies all needs up front, which fits parallel questions ("what did source A report, and what did source B report?"), most of MultiHop-RAG. For sequential questions ("the spouse of the director of X"), iterative retrieval, which answers the first need and then queries for the next, is the natural extension ([ADR-0008](docs/adr/0008-context-layer-method.md) section 4). MuSiQue, already set up, tests this by hop type.
- **Chunk ranking within retrieved documents.** For 69% of the gold facts not yet in S's context, a need already named the fact's article, but the fact's chunk didn't reach any query's top 20. Ranking chunks within the documents each need targets is the most direct next step.
- **Larger corpora.** Exact k-NN on one node suits a corpus of this size and keeps runs exactly repeatable. A much larger corpus would move to an approximate index, after measuring its effect on coverage.
- **A long-lived service.** `kb ask` runs a single function, `Answer(question)`, so an HTTP server around it is a thin wrapper that keeps the models loaded. Continuous ingestion would add document versions and a metadata store ([ADR-0004](docs/adr/0004-tech-stack.md) section 7).

## Decision records

| ADR | Decides |
|---|---|
| [0001](docs/adr/0001-benchmark-selection.md) | Benchmark selection: MultiHop-RAG, primary; MuSiQue, secondary |
| [0002](docs/adr/0002-document-chunk-model.md) | Documents, chunks, character spans and citations |
| [0003](docs/adr/0003-evaluation-protocol.md) | Evaluation protocol: splits, systems, metrics, output gate, judge, statistics |
| [0004](docs/adr/0004-tech-stack.md) | Tech stack, run records, and one source of truth for numbers |
| [0005](docs/adr/0005-models-and-budget.md) | Generator, tokenizer, evidence budget and judge model |
| [0006](docs/adr/0006-retrieval-models-and-runtime.md) | Embedder, reranker and model runtime |
| [0007](docs/adr/0007-baselines-and-context-assembly.md) | Search engine, baselines B1–B3, context format, chunk size |
| [0008](docs/adr/0008-context-layer-method.md) | The context layer: need splitting, per-need reranking, round-robin assembly |
