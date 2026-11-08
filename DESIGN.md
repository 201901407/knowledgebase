# Design

This system is a knowledge base that works as a **context layer** for a language model. Given a question, it retrieves evidence from a document collection, assembles it into a context, and has the generator answer from that context alone. Every claim in the answer cites an exact sentence in a source document.

The hard part is assembling the context. A question that spans several documents has several **information needs**, and a single retrieval pass usually serves only one of them well. The design is built to solve this, while keeping every answer traceable and every result reproducible.

Each decision is recorded, with alternatives and evidence, in an architecture decision record (ADR) under [`docs/adr/`](docs/adr/README.md). This document explains how the pieces fit together.

## Principles

1. **The LLM for language, rules for everything else, and rules check the LLM.** The LLM is used only where language understanding is required: splitting a question into needs, and writing the answer. Every other step is deterministic code. Rules validate the LLM's structured output, and fall back to a safe default when it is unusable ([ADR-0008](docs/adr/0008-context-layer-method.md)).
2. **Every claim resolves to a character span.** Documents are stored unmodified. Every chunk and sentence is a character range in the original text. A citation identifies the exact sentence, and code rejects any citation to a sentence the model wasn't shown ([ADR-0002](docs/adr/0002-document-chunk-model.md)).
3. **Raw outputs are the record.** Each stage writes its full output: candidates, scores and ranks, assembled contexts, and raw LLM replies. All metrics are recomputed from these records, and an independent audit re-derives them ([ADR-0004](docs/adr/0004-tech-stack.md)).
4. **Few moving parts.** One Go binary, one search engine, plain files. No database, no workflow engine, no cache layer ([ADR-0004](docs/adr/0004-tech-stack.md)).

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

**An example.** One evaluation question asks about a Sporting News article on a boxing match *and* a Zee Business article on a cricket final. S splits it into two needs, one per article, plus the original question. Each need gets its own retrieval, so the boxing article isn't outranked by the many cricket chunks. Round-robin assembly gives both needs space in the budget. The generator answers with citations, and the output gate verifies them. (The single-query baseline filled its whole context with cricket chunks and abstained. See [EVAL.md](EVAL.md).)

## Components

### Documents, chunks and spans

Each news article is one document, stored unmodified. Documents are split into **chunks of about 128 tokens**. Chunking is paragraph-aware: whole paragraphs are packed together, and long paragraphs are split only at sentence boundaries. Chunks never overlap and never cross documents. The 128-token size was chosen on the tuning split from a grid of 128, 256 and 320 ([ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).

Every chunk and sentence is stored as a character span `[start, end)` in the original text, in Unicode code points. This one choice simplifies three things:
- a citation is a span;
- gold evidence is mapped to spans the same way;
- all-evidence coverage is an exact span-overlap check.

Each chunk is indexed with a contextual header (*title · source · date*), so a query such as "the TechCrunch article" can match it. The header helps retrieval but is not citable: claims can cite only the article's own text ([ADR-0002](docs/adr/0002-document-chunk-model.md)).

### Retrieval

All systems share one **OpenSearch** index with BM25 and dense vectors from **`bge-base-en-v1.5`**. The BM25 and dense result lists are fused by reciprocal rank fusion (k = 60) in Go. The top candidates are reranked by a cross-encoder, **`bge-reranker-large`** ([ADR-0006](docs/adr/0006-retrieval-models-and-runtime.md), [ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).

Retrieval is deterministic:
- **Exact k-NN.** Dense retrieval scores every chunk vector, with no approximate index. At 14,210 chunks this is fast enough, and results are identical on every run.
- **Stable ordering.** One shard, and ties broken by chunk id, so a query always returns the same ranked list.
- **Pinned models.** The embedder and reranker run in a small Python process at pinned revisions, with checksum-verified safetensors weights. Go communicates with it over JSON lines on stdin and stdout. The process has no logic of its own.

This pipeline, run once with the whole question, is the baseline **B3**. S reuses it unchanged for each need's query. So any gain comes from what S adds, not from a different retrieval setup.

### The context layer (S)

S changes three things about how the baseline builds its context ([ADR-0008](docs/adr/0008-context-layer-method.md)).

**1. Split the question into information needs.** One short LLM call returns one to four focused queries as JSON. Rules then validate the split:
- duplicates are removed, and the list is capped at four;
- an **anchor check** restores any quoted phrase, named source or date the split dropped, as an extra rule-based need;
- the original question is always kept as one more query.

If the reply can't be parsed, S falls back to the original question alone, which is exactly the baseline's retrieval.

**2. Per-need retrieval and reranking.** Each query runs the baseline pipeline. The cross-encoder scores each chunk against the query that retrieved it, not against the whole question. A chunk that fully answers one need now scores high, instead of looking only partly relevant to a multi-part question. Reranking the top 20 per query was enough: on the tuning split, depth 50 completed the evidence for no additional questions, at 2.5 times the reranking cost.

**3. Round-robin assembly.** The context is filled in turns: each need's best chunk, then each need's second best, and so on, with the original question last. Reranker scores from different queries aren't comparable, because one strongly matching query scores high everywhere. Merging by score would let one need take over the context. Round-robin guarantees every need a share of the 2,048-token budget.

**Single pass, by design.** S retrieves once per need, with no coverage check and no re-retrieval. A second pass would need a tuned threshold, and it would hide where evidence was lost. With a single pass, every missing gold fact can be attributed to one step: the split, the retrieval, or the budget. [EVAL.md](EVAL.md) uses this attribution to identify the next improvements.

**Modest overhead.** S adds one short LLM call per question and about 1.4 times the baseline's reranking work (see [Trade-offs](#trade-offs)).

### Generation and provenance

Every system uses the same generator (`openai/gpt-oss-20b`, temperature 0, fixed seed), the same answer prompt and the same 2,048-token evidence budget, counted exactly with the generator's tokenizer (`o200k_base`). The context format is shared too. Each document appears once with its header, followed by its chunks in text order, with every sentence numbered (`[S1]`, `[S2]`, …).

The generator returns a short answer and an explanation whose sentences cite those handles. The provenance check then runs in code:
1. **Resolve.** Each handle maps to a document id and the sentence's exact character span.
2. **Reject.** A handle that wasn't in the context is an invalid citation.
3. **Gate.** Any explanation sentence without a valid citation is removed before the answer is shown. If nothing sourced remains, the answer becomes "Insufficient information." ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 3.6).

So every sentence the user sees has a source. Abstention is a first-class outcome: the prompt asks for "Insufficient information." when the evidence is insufficient, and the evaluation scores it as correct on null questions.

## Asking a question

`kb ask` runs S on one question, with exactly the evaluated settings. It prints the queries, the answer, and every source down to the sentence:

```text
$ kb ask "Who is the individual associated with the cryptocurrency industry facing a criminal trial
          on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"

Answer: Sam Bankman‑Fried

  The Verge reports that Sam Bankman‑Fried, founder of FTX, is on trial for wire fraud and conspiracy. [1, 2, …]
  TechCrunch also reports that Sam Bankman‑Fried is facing a criminal trial for fraud and conspiracy. [6, 7]

Sources:
  [1] The FTX trial is bigger than Sam Bankman-Fried · The Verge · 2023-09-28
      mhr-65f314cd10, characters 520-684
      "Bankman-Fried, the founder of FTX and Alameda Research, is facing seven counts of criminal charges: …"
  …
```

Loading the models takes about 10 seconds. After that, a question takes about 5 seconds. A single function, `Answer(question)`, does the work, so serving it over HTTP would be a thin wrapper ([ADR-0004](docs/adr/0004-tech-stack.md) section 7).

## Run records and reproducibility

The evaluation runs as `kb` commands (`ingest`, `split`, `eval`, `judge`, `report`). Each stage writes one JSON line per question ([ADR-0004](docs/adr/0004-tech-stack.md)).

- **Runs are keyed by configuration.** A run's directory name is a hash of every setting that affects its output, such as the model, prompt version, index and budget. A changed setting creates a new run, so results never mix.
- **Stages are resumable.** Each question's line is written when it finishes, so an interrupted run resumes where it stopped.
- **Raw outputs are committed.** Every candidate with its scores and ranks, every assembled context and every raw generator reply is committed under `runs/`. Scoring always re-parses the raw replies.
- **One source of truth for numbers.** `make eval` rebuilds [`results/mhr.md`](results/mhr.md) from the runs listed in [`results/mhr_runs.json`](results/mhr_runs.json), after checking each run's configuration. `make audit` re-derives every number with independent Python code. A fresh clone reproduces the results byte for byte, without API keys or models.

## Trade-offs

Each choice below gains something the design needs, and accepts a known cost. Costs are measured on the evaluation split where possible.

- **Splitting into information needs.** *Gain:* it enables per-need retrieval, which raises all-evidence coverage from 40.4% to 55.1%. *Accepted:* one extra LLM call per question, of about 250 input and 110 output tokens, with a median latency of 0.22 seconds. S runs 3.5 queries per question on average, each reranking 20 chunks, which is about 1.4 times the baseline's 50 reranked pairs.
- **A single retrieval pass.** *Gain:* no tuned threshold, and every missing gold fact can be attributed to one step. *Accepted:* S doesn't re-search when a need's results are weak, and it can't resolve sequential needs. Iterative retrieval is the extension (see [Scope and next steps](#scope-and-next-steps)).
- **Round-robin assembly.** *Gain:* every need gets a share of the context. The ablation shows +7.2 points of coverage over merging by reranker score. *Accepted:* a need that is already well served still takes its turns, and so does a poorly split need. The original question query and the anchor check guard against the second case.
- **A fixed 2,048-token budget.** *Gain:* every system gets the same evidence budget, so comparisons are controlled, and generator cost is predictable. *Accepted:* more needs means fewer chunks per need. About 19 chunks are shared by 3–4 queries. 24% of the gold facts missing from S's contexts were in a query's reranked list but fell below its share.
- **128-token chunks.** *Gain:* precise citations, and more distinct chunks fit in the budget. 128 was chosen over 256 and 320 on the tuning split. *Accepted:* less surrounding text per chunk. The contextual header (*title · source · date*) restores document-level context for retrieval.
- **The output gate.** *Gain:* every shown sentence has a valid citation. *Accepted:* the gate removes 12.1% of S's sentences, which changes its accuracy by 0.7 points (75.7% before the gate, 75.0% after).
- **A hosted generator at temperature 0 with a fixed seed.** *Gain:* fast, inexpensive generation. *Accepted:* replies can vary between calls. The committed raw replies are the record, so every reported number reproduces exactly.
- **Exact k-NN on one shard.** *Gain:* identical rankings on every run. *Accepted:* search cost grows linearly with the corpus. At 14,210 chunks it is fast. A much larger corpus would move to an approximate index, after measuring its effect.
- **A CLI over plain files.** *Gain:* few moving parts, and every output is an inspectable file. *Accepted:* `kb ask` loads the models on each call, which takes about 10 seconds. `Answer(question)` can move behind an HTTP server that keeps them loaded.

## Failure modes

Each stage has known ways to fail. For each one, the design either detects it and falls back to a safe default, or measures it in every run. The counts are from the 300-question evaluation split.

### Context layer

S's contexts are missing 182 gold facts across the 265 answerable questions. Because S retrieves in a single pass, each one is attributed to exactly one step ([ADR-0008](docs/adr/0008-context-layer-method.md) section 3).

| Failure | How the design handles it | Evaluation split |
|---|---|---|
| The split reply is unparseable or empty | S falls back to the original question alone, which is exactly the baseline's retrieval | 1 of 300 questions |
| The split drops a quoted phrase, named source or date | The anchor check adds a rule-based need that restores it | A rule need was added for 72 of 300 questions |
| The split misses a part of the question | The original question is always kept as one more query | 13 of 182 missing facts (7%) |
| A need names the fact's article, but the fact's chunk isn't in any query's top 20 reranked chunks | Recorded per fact, with every candidate's scores and ranks | 126 of 182 (69%); the main next step |
| The fact's chunk is in a query's reranked list, but below that query's share of the budget | Round-robin assembly guarantees every need its turns | 43 of 182 (24%) |
| One need depends on another's answer (a sequential question) | The original question still retrieves for the whole question | Almost none in MultiHop-RAG; iterative retrieval is the extension |

### Generation

| Failure | How the design handles it | Evaluation split, S |
|---|---|---|
| A sentence cites a handle that wasn't in the context, or has no citation | The output gate removes the sentence. If nothing sourced remains, the answer becomes "Insufficient information." | 65 of 537 sentences removed (12.1%); 3 answers shown as abstentions |
| A sentence cites a real source sentence, but claims more than it says | The gate checks citations, not support, so the citation judge measures this. The judge is validated against hand labels (κ 0.60–0.68) | Citation recall 70.2% (baseline 68.1%, oracle 81.3%); a claim-level support check is a next step |
| The generator declines an answerable question | Scored as wrong, so it shows in accuracy. More complete evidence is the main remedy | 9.4% of answerable questions, against 20.4% for the baseline |
| The generator answers a null question | The prompt asks for "Insufficient information." when evidence is insufficient | 1 of 35 null questions |

### Operations

| Failure | How the design handles it |
|---|---|
| Rate limits, timeouts, server errors, or provider parse failures (`output_parse_failed`, `json_validate_failed`) | Retried with backoff a bounded number of times, and never recorded as answers. When the bound is reached, the run stops |
| An interrupted run | Each question's line is written when it finishes. A half-written last line is ignored, and the run resumes where it stopped |
| The context changes between retrieval and answering | The answer stage rebuilds each context from the recorded ranked list, and stops on any mismatch |
| A run from a different configuration is reported | Run directories are keyed by a configuration hash, and `kb report` checks each listed run's configuration and stops on a mismatch |
| A hosted model's reply changes between calls | Raw replies are committed and re-parsed, and every number comes from them. A live `kb ask` can differ from the recorded run on close cases |
| The model driver fails | The command stops with the driver's error output, and nothing partial is recorded for that question |

## Scope and next steps

- **Parallel information needs.** S identifies all needs up front. This fits parallel questions such as "what did source A report, and what did source B report?", which is most of MultiHop-RAG. In sequential questions, one need depends on another's answer ("the spouse of the director of X"). For these, S still retrieves with the original question. Iterative retrieval, which answers the first need and then queries for the next, is the natural extension ([ADR-0008](docs/adr/0008-context-layer-method.md) section 4).
- **Chunk ranking within retrieved documents.** For 69% of the gold facts not yet in S's context, a need already named the fact's article, but the fact's chunk didn't reach any query's top 20 (see [Failure modes](#failure-modes)). Ranking chunks within the documents each need targets is the most direct next step.
- **Larger corpora.** Exact k-NN on one node suits a corpus of this size and keeps runs exactly repeatable. A much larger corpus would move to an approximate index, after measuring its effect.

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
