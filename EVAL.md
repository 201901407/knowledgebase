# Evaluation

Some questions need facts from several documents. A single retrieval pass usually serves only one of the question's **information needs** well. The context layer (**S**) addresses this directly: **it splits the question into its information needs, retrieves for each need separately, and assembles the context round-robin, so every need gets a share of the evidence budget.**

This document evaluates S on an open multi-document benchmark. It compares S with a strong hybrid retrieval baseline, with everything else held equal.

S assembles the complete evidence far more often. As a result, it answers more questions correctly and wrongly declines fewer answerable ones. Every claim it shows cites an exact source sentence.

| Results on the evaluation split | Baseline (B3) | Context layer (S) | Difference [95% CI] |
|---|---|---|---|
| All-evidence coverage (265 answerable questions) | 40.4% | **55.1%** | **+14.7** [+9.4, +20.0] |
| Answer accuracy (all 300 questions) | 68.0% | **75.0%** | **+7.0** [+2.3, +12.0] |
| Answerable questions wrongly declined (265) | 20.4% | **9.4%** | **−10.9** [−16.2, −6.0] |

Every number comes from [`results/mhr.md`](results/mhr.md). `make eval` rebuilds that file from the committed raw outputs, and `make audit` re-checks it with independent code. Intervals are paired-bootstrap 95% confidence intervals, in percentage points.

## An example

Here is a question from the evaluation split:

> *Does the 'Sporting News' article attribute Elijah Garcia's 16th victory to a knockout, while the 'Zee Business' article credits the India national cricket team with a World Cup win by defeating Sri Lanka in the finals?*

The question joins two unrelated stories: a boxing match and a cricket final.

- **The baseline** retrieves once with the whole question. The cricket half dominates the query. All 18 chunks in its context are about cricket, and none is about the fight. So the model answers "Insufficient information."
- **S** splits the question into two information needs, one per article, and retrieves for each. Both gold articles reach the context, and S answers correctly: Yes.

This pattern is common. With a single query, the baseline assembles the complete evidence for only 40% of answerable questions, and its coverage drops sharply as questions need more articles ([ADR-0008](docs/adr/0008-context-layer-method.md)).

## Experimental setup

**Benchmark.** [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) (COLM 2024), at Hugging Face revision `71ac0d0b` of `yixuantt/MultiHopRAG`, checksum-verified on download, has 609 news articles from late 2023 and 2,556 questions. Each question needs facts from two to four articles. The gold evidence is annotated, so we can measure exactly whether the evidence reached the model, not only whether the answer was right. Null questions have no answer in the corpus, and test abstention ([ADR-0001](docs/adr/0001-benchmark-selection.md)).

**An evaluation split that mirrors the benchmark.** MultiHop-RAG ships as a single test set, and many of its questions are near-duplicates: the 2,255 answerable questions share only 974 distinct evidence sets. A random sample would count the same underlying question several times and leak evidence between tuning and evaluation. So the splits are built by rule ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 1):

- **Stratified by question type.** The 300 evaluation questions keep the benchmark's type proportions: 101 comparison, 96 inference, 68 temporal and 35 null.
- **One question per evidence-set group.** No underlying question is counted twice.
- **No leakage.** Each evidence-set group belongs to only one split.
- **A balanced tuning split.** The 100 tuning questions hold 25 of each type, so even rare behaviours, such as abstaining on null questions, have enough examples to tune on.
- **Reproducible.** Questions are drawn in a seeded hash order, and the id lists are committed.

**Pre-registered.** All design choices and settings were made on the tuning split. The evaluation split was used only for the final runs. The headline metrics and comparisons were fixed before any system was built.

**A strong baseline.** B3 is standard hybrid retrieval: BM25 and dense retrieval (`bge-base-en-v1.5`), fused by reciprocal rank fusion, with the top 50 reranked by a cross-encoder (`bge-reranker-large`).

**Scope.** The evaluation uses 300 of the benchmark's 2,556 questions. The full set holds only about 1,275 independent questions (974 evidence-set groups plus 301 null), and paired comparisons on 300 already separate the systems. All 1,275 would roughly halve the margin of error at about four times the cost ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 1.1). All systems share one generator, so the comparison isolates context assembly. The citation judge covers the first 232 of the 300 questions, including 80% of the questions where S and the baseline can be compared. MuSiQue is set up as the next benchmark, with its evaluation split untouched ([ADR-0001](docs/adr/0001-benchmark-selection.md#amendment-scope-of-this-submission)).

**Controlled comparison.** Every system uses the same generator (`openai/gpt-oss-20b`, temperature 0, fixed seed), the same answer prompt, the same 128-token chunks and the same 2,048-token evidence budget. Only the context each system assembles differs ([ADR-0005](docs/adr/0005-models-and-budget.md), [ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).

## Results

### S assembles the complete evidence far more often

![Bar chart of all-evidence coverage on 265 answerable questions: context layer S 55.1%, hybrid retrieval with reranker B3 40.4%, BM25 only 37.7%, dense retrieval only 24.9%; S minus B3 is +14.7 points, 95% CI +9.4 to +20.0.](docs/img/evidence-coverage.svg)

**All-evidence coverage** is the share of answerable questions whose context contains every gold fact. It measures the context layer directly, with no generator involved. S reaches **55.1%**, against **40.4%** for the baseline: 14.7 more questions in every 100.

The gain holds for every question type. It is largest on inference questions, the hardest to retrieve for, where S nearly doubles coverage, from 18.8% to 35.4%.

The single-retriever baselines show where the gain comes from. BM25 alone reaches 37.7%, close to the full hybrid baseline, and dense retrieval alone reaches 24.9%. Better fusion and reranking of a single query's results add little. The gain comes from giving each information need its own query.

### Better evidence gives better answers

S answers **75.0%** of questions correctly, against **68.0%** for the baseline (+7.0 points). On the questions where they disagree, S is right 39 times and the baseline 18 times (McNemar's exact test, p = 0.0075). S leads on every question type.

S also wrongly declines far fewer answerable questions: 9.4%, against 20.4%. The baseline often abstains because its context is incomplete, as in the example above. S keeps abstention where it belongs: it still correctly declines 34 of the 35 null questions.

The chart below calibrates these numbers, from simple floors up to an oracle ceiling:

![Bar chart of answer accuracy: oracle with gold evidence, 75.1% on the 265 answerable questions; context layer S 75.0%; baseline B3 68.0%; closed-book model memory B0 56.3%; majority answer per type F1 54.7%; always answering Yes F2 32.0%; S minus B3 is +7.0 points, 95% CI +2.3 to +12.0.](docs/img/accuracy-ladder.svg)

- **Floors.** Many answers are Yes or No, so answering each question type's majority answer (F1) already scores 54.7%. S is 20.3 points above this floor, and the baseline 13.3.
- **Closed-book (B0).** With no retrieval, the same model scores 56.3%. It recalls some well-known 2023 news. But on comparison questions it is at the floor (63.4% against 64.4%), and it declines only 3 of the 35 null questions, where S declines 34. S scores 18.7 points above the closed-book model.
- **Oracle ceiling (C1).** Given only the gold evidence chunks, the same model scores 75.1% on answerable questions. That is 10.6 points above the baseline, but only 3.0 above S. **S closes about 70% of the gap between the baseline and the oracle.**

### Every claim is traceable to its source

**Provenance is built into the answer format.** The model cites evidence sentences by handle, such as `[S4]`. Each handle resolves to a document id and the sentence's exact character offsets in the original text ([ADR-0002](docs/adr/0002-document-chunk-model.md)).

**An output gate enforces it.** Before an answer is shown, the gate removes any sentence without a valid citation. If nothing sourced remains, the answer becomes "Insufficient information." ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 3.6). So every sentence the user sees has a source. The gate removes about one sentence in eight, and changes S's accuracy by only 0.7 points.

**Citation support is measured by an LLM judge.** A valid citation should also support the claim. Following ALCE, an LLM judge checks each shown claim against the sentences it cites:
- **Citation recall** is the share of claims fully supported by their citations.
- **Citation precision** is the share of citations relevant to their claim.

The judge (`qwen/qwen3.8-27b`) is from a different model family than the generator, so it never grades its own family's output. It covers the first 232 of the 300 evaluation questions in the committed split order, including 80% of the questions where S and the baseline can be compared.

**S's gains come with no loss in citation quality:**

| | Baseline (B3) | S | Oracle (C1) |
|---|---|---|---|
| Citation recall | 68.1% | 70.2% | 81.3% |
| Citation precision | 80.0% | 80.2% | 94.8% |

S keeps this quality while grounding answers in more documents: 93.0% of its answers cite two or more documents, against 88.3% for the baseline. S reaches about 86% of the oracle's citation recall. Most remaining unsupported claims are partly supported: they add a detail, a characterisation or a source attribution beyond what the cited sentences state. This comes from the generator's synthesis step, and it appears for every system, the oracle included.

**The judge is validated against human labels.** On 50 tuning-split claims labelled blind by hand, it agrees with the human label on 80–84% of claims (Cohen's κ 0.60–0.68, depending on two borderline claims). This meets the pre-registered bar of κ ≥ 0.6. Its disagreements run in both directions, so the rates are a fair estimate, applied identically to every system. The judge is also consistent: two independent passes over the same 197 tuning-split answers agree on 91.7% of verdicts ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 3.4).

### Why S works: ablations

Each ablation removes one component of S and measures the change in all-evidence coverage ([ADR-0008](docs/adr/0008-context-layer-method.md) section 7):

| Component removed | Change in coverage |
|---|---|
| **Round-robin assembly** (replaced by merging all needs' chunks by reranker score) | −7.2 points [−11.3, −3.4] |
| **Per-need reranking** (each chunk reranked against the full question instead of its own need) | −5.3 points [−9.1, −1.5] |
| Original question kept as an extra query | no significant change |
| Anchor check (restores quoted phrases, sources and dates the split dropped) | no significant change |

The first two components are the core of S, and they carry the gain. The last two are safety nets. They are neutral on this benchmark, and protect against poor splits on other question styles.

**Both variants of the design beat the baseline.** The per-need-reranking ablation was also run end to end. It keeps S's core, one query per information need with round-robin assembly. It answers 79.0% correctly, also well above the baseline's 68.0%. Its 4.0-point lead over S is within the range of chance (S − ablation −4.0 [−8.3, +0.0]). It also comes from the answering step, not from better evidence: S's coverage is 5.3 points higher. In the 17 questions where S had all the gold evidence but the ablation answered better, the differences were mostly close calls on complex yes/no questions, plus a few two-part answers and cautious refusals. Both variants confirm that retrieving per information need is what drives the gain. S's configuration was fixed on the tuning split before the evaluation run, and it is reported as configured.

## Failure analysis: where S can improve next

S retrieves once per need, so every gold fact not yet in its context can be attributed to one step: the split, the retrieval, or the budget. This makes the next steps clear:

- **Chunk ranking within retrieved documents.** For most gold facts not yet in S's context (182 across 265 questions), a need already targeted the right article, but a different chunk of it ranked higher. On the tuning split, the gold article was among the first-stage results for 204 of 205 facts. The next gain is in ranking chunks within documents S already retrieves.
- **Temporal reasoning.** On temporal questions, S already matches the oracle (57.4% each). Further gains here depend on the generator's reasoning over dates.
- **Two-part yes/no questions.** Some comparison questions ask two things at once, but carry one gold label. The generator sometimes answers both parts ("No, Yes"), which exact match doesn't credit. This affects every system, the oracle included, so it doesn't change the comparisons. An example from the evaluation split:

  > *Did the Sporting News report a defeat for the Dallas Cowboys against the Seattle Seahawks in Week 13 of the NFL season, and did the same source also report a win for the Philadelphia Eagles against the Miami Dolphins on "Sunday Night Football"?* (gold: "no")

  S retrieved both gold articles and answered "No, Yes", with two cited sentences: the Cowboys beat the Seahawks [S3], and the Eagles beat the Dolphins 31–17 [S8]. Both parts are correct and sourced. Exact match counts the answer as incorrect, because the gold label covers the question as a whole. The baseline and the oracle answered "Yes", misreading the first part.
- **Labels outside Yes/No.** Eleven comparison and temporal questions have gold labels such as "Consistent". Every system scores 18–27% on them.

## Reproducing the results

```bash
make datasets # download the public datasets and verify their checksums
make eval     # rebuild results/mhr.md from the committed raw outputs (no API keys or models)
make audit    # re-check every reported number with independent code
```

A fresh clone rebuilds `results/mhr.md` byte for byte, and the audit reports no problems. The two charts are drawn from that file by `python3 -I scripts/charts.py`, so they always match it. Every raw output is committed under `runs/`: retrieval lists with all scores, assembled contexts, generator replies and judge verdicts. [`results/mhr_runs.json`](results/mhr_runs.json) names the run behind each number ([ADR-0004](docs/adr/0004-tech-stack.md)).

## Next steps

- **A second benchmark.** MuSiQue is already set up. Its free-text answers can't be guessed, which complements MultiHop-RAG's yes/no-heavy mix.
- **Wider judge coverage.** Extend judging to all 300 evaluation questions.
- **Chunk ranking within retrieved documents.** Rerank chunks within the documents S already retrieves. This targets most of the remaining evidence.
- **Claim-level support check.** Verify each sentence against its citation before showing it, to bring citation recall closer to the oracle.
- **Budget sensitivity.** Report all-evidence coverage for B3 and S at budgets from 1k to 12k tokens. It re-assembles the recorded ranked lists, so it needs no new searches or model calls ([ADR-0007](docs/adr/0007-baselines-and-context-assembly.md)).
- **Scoring choice.** Compare per-need and full-question reranking end to end on the tuning split.
- **Two-part questions.** Add an answer-format rule for questions that ask two things. This would help every system.
- **Label review.** Tag each incorrect answer as a system or a label error, and report the label-error rate ([ADR-0003](docs/adr/0003-evaluation-protocol.md) section 5).
