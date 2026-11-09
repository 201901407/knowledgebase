# ADR-0003: Evaluation protocol

- **Status:** Accepted (sections 3.6 provenance and 3.7 pre-eval checklist added; amended by [ADR-0004](0004-tech-stack.md#amendment-to-adr-0003), [ADR-0005](0005-models-and-budget.md#amendment-to-adr-0003), [ADR-0006](0006-retrieval-models-and-runtime.md#amendment-to-adr-0003))
- **Depends on:** [ADR-0001](0001-benchmark-selection.md) (benchmark selection), which this ADR amends (see [Amendment to ADR-0001](#amendment-to-adr-0001))
- **Evidence:** `scripts/check_datasets.py`, `data/checks/*_flags.jsonl`, and the split analysis described below

## Decision summary

| Area | Decision |
|---|---|
| Splits | MultiHop-RAG: **100 tuning** (balanced by type) / **300 eval** (proportional, at most one per evidence-set group, no group overlap). MuSiQue: **50 tuning** (train split) / **200 eval** (dev, answerable only, at most one per final sub-question). Fixed seeds; id lists committed. |
| Systems | Floor **F1–F2**, baselines **B0–B3**, ours **S** and its ablations **S−x**, ceiling **C1**. Same generator LLM, evidence token budget and answer/citation prompt for every LLM-based system. Main comparison: **S vs B3**. |
| Metrics | Deterministic wherever gold labels allow (context coverage, answer accuracy, gold-overlap citations). An LLM judge **only** for per-claim citation support, validated against about 50 hand labels. Headline metrics are fixed in advance. |
| Significance | Paired bootstrap 95% CIs on S − B3 and on each ablation; McNemar's test for per-question accuracy. |
| Reproducibility | Temperature 0, raw outputs as resumable JSONL stage files (ADR-0004). `make eval` re-scores from raw outputs without API keys; ~~`make eval-live` regenerates them~~ (dropped: ADR-0004 section 8). |

The rest of this ADR explains **why** each choice was made and which alternatives were rejected.

---

## 1. Splits

### 1.1 Use a subset, not the full benchmark

**Decision.** Evaluate on 300 MultiHop-RAG and 200 MuSiQue questions. The remaining questions stay untouched.

**Why.**
- **Cost.** Each eval question passes through about 8 systems plus judging, roughly 23 LLM calls. 300 questions is about 6,900 calls; all 2,556 would be about 59,000.
- **Most of the full set isn't independent.** The 2,255 non-null MultiHop-RAG queries share only **974 distinct evidence-article sets** (up to 26 queries per set). After de-duplication, only about 1,275 independent questions exist (974 groups plus 301 null).
- **Returns shrink quickly.** The 95% margin on a single accuracy figure is at most ±5.7 points at n = 300, against ±2.7 at n = 1,275: about 4× the cost for about half the margin. Paired system comparisons on the same questions are tighter than single-score margins.
- **A documented, reproducible subset** supports the same conclusions at a fraction of the cost.
- **Precedent.** IRCoT (Trivedi et al., ACL 2023), a widely used multi-hop RAG method evaluated on MuSiQue, used 100 tuning and 500 test questions per dataset.

**Rejected.** *Full benchmark:* unaffordable, and mostly near-duplicates. *Fewer than 200 eval questions:* margins of ±7 points or more would hide realistic gains.

**Bonus.** Untouched questions allow an optional **confirmation run** on fresh questions if budget allows.

### 1.2 Make our own tuning/eval split, grouped by evidence

**Decision.** MultiHop-RAG ships as a single test set, so we split it ourselves. The unit of splitting is the **evidence-set group** (queries with exactly the same set of gold articles). A group goes entirely to tuning or entirely to eval, and eval takes **at most one query per group**.

**Why.**
- We make design choices (chunk size, k, prompts, thresholds). Making them on the questions we report results on inflates the results: overfitting by hand.
- Near-copies split at random would put the same evidence in both tuning and eval, which is **leakage**.
- Several near-copies in eval would count one underlying question many times and overstate confidence.

**Rejected.** *Random query-level split:* leaks through near-copies. *No tuning set (tune by intuition):* the choices would still be fitted to whatever we looked at, only without any record of it.

### 1.3 Tuning set balanced by type; eval set proportional

**Decision.** MultiHop-RAG tuning has 25 each of inference, comparison, temporal and null. Eval keeps the dataset's type proportions (about 12% null).

**Why.** A proportional 100-query tuning set would hold only about 12 null queries, too few to set the abstention threshold. Tuning needs enough examples of each behaviour; eval needs the real mix so the reported numbers mean something.

### 1.4 Tuning size of 100 is enough

**Why.** We aren't training a model; we're choosing among a handful of options for about 5–10 settings. 100 questions reliably separates options that differ by about 10 points or more, and smaller differences are noise at any affordable size. Overfitting comes from **trying too many configurations**, so the list of tuning decisions is kept short and written down in the method ADR. Tuning is rerun often, so its cost multiplies.

### 1.5 MuSiQue: train for tuning, dev for eval, answerable only

> Amended by [ADR-0006](0006-retrieval-models-and-runtime.md#6-tuning-scope-multihop-rag-only): every setting is tuned on MultiHop-RAG only; MuSiQue train serves only the generator-selection experiment, and MuSiQue is run once with frozen settings.

**Decision.** Tune on 50 questions from MuSiQue **train**, and evaluate on 200 from **dev**, filtered and sampled as follows:
- Drop questions with fewer than 2 distinct gold titles (54 in dev, 2.2%).
- Drop duplicate question texts.
- Sample **at most one question per final sub-question**, stratified by hop type.
- Use **answerable questions only**.

**Why.**
- **Test has no released answers**, so dev is the only scorable split. Train is fully disjoint from dev, so tuning on it can't leak.
- **Fewer than 2 titles** isn't a multi-document question.
- **One per final sub-question:** dev's 2,417 questions contain only **781 distinct final steps**; 84% share their final step with another question. One broken step ("about 400 years") is reused in 28 questions. Without this rule, errors are correlated and the effective sample is much smaller than it looks.
- **Answerable only:** MuSiQue was built for reading comprehension over 20 given paragraphs. We use it in the pooled open-corpus setting common in RAG research. Its unanswerable twins were made by removing a gold paragraph from the twin's own 20, but in **2,417 of 2,417 pairs** that paragraph is still in the pooled corpus via the answerable twin, so the "unanswerable" label is wrong. Abstention is measured on MultiHop-RAG's null queries, which were built for a shared corpus.

### 1.6 Rules that keep the split honest

- Sampling uses fixed seeds and a committed script; the resulting **id lists are committed**.
- All exclusion rules are applied **before any system runs**, identically for every system. No question is dropped after its results are seen.
- The eval set is run only to produce reported results. Every design choice is made on the tuning set.
- Few-shot prompt examples, if any, come from the tuning set or MuSiQue train, never from eval.

---

## 2. Systems compared

| Tier | ID | System | Role |
|---|---|---|---|
| Floor | F1 | Majority class per question type (script) | How far guessing gets |
| | F2 | Always "Yes" (script) | Same, without using the type label |
| Baselines | B0 | Closed-book LLM, no retrieval | Contamination check |
| | B1 | BM25 top-k RAG | Standard keyword baseline |
| | B2 | Dense top-k RAG | Standard semantic baseline |
| | B3 | Hybrid (BM25 + dense) + reranker RAG | **Strongest standard baseline; main comparison** |
| Ours | S | Our context layer | — |
| | S−x | S with one component removed | Ablations; at least 2, defined in the method ADR |
| Ceiling | C1 | Oracle: gold evidence given to the LLM | Upper bound |

IDs are used in configs, run directories and EVAL.md tables, so every number traces to one configuration.

### 2.1 Why these baselines

- **B3 is the comparison that counts.** Beating only BM25 or dense retrieval is unconvincing; hybrid retrieval with reranking is the strong standard practice. S is judged against B3.
- **B1 and B2** show how much each retrieval family contributes, and they're the standard reference points.
- **B0** measures contamination: Wikipedia (2021) and late-2023 news may be partly memorised. If B0 scores high, retrieval gains look small, and we need to know that.
- **B0's prompt (amended).** The answer prompt says to use only the evidence and to abstain without it, so with no evidence it would abstain every time and measure nothing. B0 therefore uses a closed-book variant (`answer-closed-v1`): the same model, decoding settings and reply format, and the same short-answer and abstention rules, but it asks for an answer from the model's own knowledge, with no evidence and no citations. Having no sources, B0 isn't a provenance-bearing system, and the output gate doesn't apply. It's scored on its own answer, as a contamination check, not as a competitor.

### 2.2 Why the floor and ceiling rows

They aren't competitors. They calibrate what the other numbers mean.

- **F1 scores 53% on MultiHop-RAG** (1,354 / 2,556) without reading anything: "Yes" for comparison (60%) and temporal (46%), "Sam Bankman-Fried" for inference (33%), "Insufficient information." for null (100%). F1 uses the question-type label, which real systems don't get, so **F2** ("Yes" to everything, 31%) is reported alongside it. Without these rows, a reader can't tell that 58% is barely above guessing. Both are reported for MultiHop-RAG only; MuSiQue answers are too varied for guessing. **(Amended.)** F1's answer for each type is the most common gold answer of that type among the MultiHop-RAG questions *outside* the eval split, so no eval label is used; ties go to the alphabetically first answer. Both floors are computed by `kb report` from the dataset and the split list, with no model calls.
- **C1 (oracle)** gives the same LLM and prompt the gold articles, trimmed to the same token budget. It splits the remaining error into retrieval loss (C1 − S) and reasoning or label error (100% − C1). That supports claims like "S closed half the gap between B3 and the ceiling", which mean more than a raw difference. It also shows when more retrieval work stops paying off.

### 2.3 Fairness controls

Every LLM-based system (B0–B3, S, S−x, C1) uses the **same generator model, the same decoding settings, the same answer-and-citation prompt format, and the same evidence token budget**.

**Why a token budget rather than the same k.** Systems may chunk differently. Ten 1,000-token chunks aren't comparable to ten 200-token chunks, so equal k could hand one system five times more evidence. An equal token budget compares what each system chooses to show the LLM.

**Why baselines also cite.** Citation metrics are only comparable if every system is asked to cite in the same format.

### 2.4 Why not reuse published numbers

Published results use different LLMs, corpus setups and prompts, so they aren't comparable. Every row is run in our own setup. Published retrieval figures may appear as clearly labelled context only.

---

## 3. Metrics

### 3.1 Principle: deterministic wherever the gold labels allow

Both benchmarks give us gold evidence (MultiHop-RAG: verbatim facts with source articles; MuSiQue: supporting paragraphs). So everything that compares output against those labels is computed **deterministically**, with no model in the loop. An LLM judge is used for exactly one question that gold labels can't answer (section 3.4).

### 3.2 Metrics by layer

| Layer | Metric | Headline | Method |
|---|---|---|---|
| Context | **All-evidence coverage:** share of queries where *every* gold document reaches the LLM's context | ⭐ | Deterministic |
| | Evidence recall (share of gold facts or paragraphs in context); Hits@k and MRR | | Deterministic |
| Answer | MultiHop-RAG accuracy after normalisation, reported per question type | ⭐ | Deterministic |
| | MuSiQue EM and F1 (official normalisation, with aliases) | ⭐ | Deterministic |
| | Abstention: correct-abstain rate on null queries **and** wrong-abstain rate on answerable queries | ⭐ | Deterministic |
| Citation | Per-claim citation precision and recall (ALCE-style support) | ⭐ | LLM judge |
| | ~~Gold-overlap citation precision: share of citations that overlap gold evidence~~ **Amended:** measured by the judged citation precision above (section 3.4), which also credits a valid citation to a non-gold article stating the same fact. Many MultiHop-RAG articles repeat the same story, so gold overlap alone would undercount relevant citations. | | LLM judge |
| | ~~Uncited-claim rate (target 0)~~ **Provenance failures:** factual claims without a valid citation (target 0; section 3.6); share of answers citing 2+ distinct documents | | Deterministic |
| Cost | LLM calls, tokens and latency per query | | Logged |

**Why all-evidence coverage is a headline metric.** It is the direct measurement of multi-document retrieval. Per-fact recall can look good while one of two required documents is always missing; coverage only counts a query when **all** of its documents arrive.

**Why answer accuracy is reported per type on MultiHop-RAG.** About 52% of answers are yes/no and the floor is 53%, so a pooled accuracy figure hides most of the signal. Inference questions (entity answers) separate systems far better.

**Why both abstention rates.** Abstaining on everything scores perfectly on null queries. The wrong-abstain rate on answerable queries is what stops that.

**Why the system outputs both a short answer and a cited explanation.** The benchmarks grade short labels (deterministic scoring), while the system's purpose is grounded synthesis with claim-level citations. Each system returns both, and each is scored by the metrics for it.

### 3.3 Answer normalisation

MultiHop-RAG labels are inconsistent (`Yes` 782 / `no` 536 / `No` 25, plus near-synonyms like "Consistent", "Consistency", "Agreement"). Lower-casing and punctuation stripping are applied to every system. ~~Any mapping of near-synonym labels to canonical classes is fixed on the tuning set before the eval run.~~

**Decided: no label mapping.** Answers are compared after lower-casing and punctuation stripping only. Comparison and temporal questions whose label is something other than Yes or No are counted, and accuracy is also reported without them.
- **Why not a mapping:** a list of words that count as Yes or No would be written by reading this one benchmark's labels. That is hand-fitting the metric to the dataset. The tuning set can't ground it either: it holds 2 such labels, against about 100 in the full set.
- **Why the comparison stays fair:** every system is scored against the same labels, so off-format labels lower all systems alike and don't favour any of them. The paired S − B3 difference is unbiased, though noisier.
- **What readers see:** the separate count and the accuracy without those questions show how much accuracy goes to label wording. That is a property of the benchmark, not of any system.
- The rule uses only the question type and the label's form, not a word list.

### 3.4 Why an LLM judge, and only for per-claim support

Gold labels say which passages support the **answer as a whole**. They don't say which passage supports each **sentence the system writes**. Matching cited ids against gold ids can't tell these two outputs apart:

> **Good:** Diego Sinagra's father is Diego Maradona **[para 18]**. Maradona was signed by Barcelona in June 1982 **[para 2]**.
>
> **Bad:** Diego Sinagra's father is Diego Maradona **[para 2]**. Maradona was signed by Barcelona in June 1983 **[para 18]**.

Both cite gold paragraphs {18, 2}, so id matching scores both as perfect. Only reading each claim against its cited passage catches the misattributed citations and the wrong date. The judge covers three cases that id matching can't:

1. A gold passage cited for a claim it doesn't support (the main case)
2. A claim with no real support next to a real citation, i.e. a hallucination
3. A valid citation to a non-gold passage that states the same fact. One MultiHop-RAG article is evidence for 496 queries, and many articles repeat the same story.

Every claim tracing to a supporting source is the system's central promise, so without the judge that promise would rest on no measurement.

**Judge design.**
- **One narrow task:** "Does passage P support claim C? yes/no." No open-ended grading. The judge sees the cited sentence within its chunk, so reference words like "He" can be resolved, but support is judged on the cited sentence (see ADR-0002, section 7).
- **A different model family from the generator**, and from any citation verifier inside S, so no model grades its own output.
- **Validated:** agreement with about 50 hand-labelled (claim, passage) pairs is reported. If agreement is poor, the judge prompt is revised on tuning data and re-validated; the final agreement is reported either way.
- **Reproducible:** ~~temperature 0,~~ verdicts stored in the raw outputs, so re-scoring needs no API calls. (Temperature amended in the judge specification below.)
- **Limited scope:** run on S, B3 and C1, the systems whose citation quality is compared.
- **Every explanation sentence is judged, cited or not** (amended by [ADR-0008](0008-context-layer-method.md#6-abstention-and-citation-checks-decided)). A cited sentence is judged against the sentences it cites. An uncited sentence, typically a conclusion that combines cited facts ("Both reports portray Google as…"), is judged against all the sentences the answer cites. No rule exempts any sentence: whether a conclusion follows from the evidence needs language understanding, which is the judge's job. The deterministic uncited-sentence rate is still reported raw. The hand-labelled validation pairs include conclusion sentences, so the judge's agreement is measured on this case too.

**Judge specification (amended).**
- **Model:** `qwen/qwen3.8-27b` on Groq (ADR-0005 section 3), called through the same OpenAI-compatible client as the generator (ADR-0004 section 6). Thinking on at low effort, with the reasoning kept out of the reply (`reasoning_format: hidden`); the reply must match a JSON schema, in the provider's default best-effort mode. Now and then the model emits malformed JSON (for example a nonsense key); the provider rejects it and the call is retried (ADR-0004 section 4). These rejections happen in the JSON keys, before any verdict, so a retry selects on format, not on the verdict. ~~Strict mode~~ was tried and rejected on the tuning split: 73 of 271 calls (27%) were rejected, against 3 of 88 (3%) in best-effort mode, and each rejected call wastes about 1,000 tokens of thinking. Thinking stays on: turning it off would cut the judge's cost from about $5 to about $2, but thinking is what lets it check every part of a claim, and provenance is the system's central promise. ~~`gemini-3.6-flash`~~ was the first choice; ADR-0005 section 3 says why it was replaced. ~~`gemini-3.8-flash`~~ took 60–140 s per call in a measured test against about 3 s for 3.6 Flash.
- **Temperature 1.0, top_p 0.95:** the model provider's recommended sampling for thinking mode. Reproducibility comes from the stored verdicts.
- **Run-to-run agreement is measured** (amended): ~~a second, independent pass re-judges the first 50 judged S answers on the eval split~~. The tuning split was judged twice in full, by two independent passes whose settings differ only in the JSON mode (strict, then best-effort; see *Model* above). JSON mode constrains the format of the reply, not the verdict, so their agreement measures how much the judge's verdicts vary between runs. The share of claim and citation verdicts that agree is reported next to the judge metrics. The planned eval repeat was dropped to keep the judge within its budget (below).
- **What it judges:** the *shown* answer (after the output gate, section 3.6). Every shown sentence is a claim and is judged against the sentences it cites. Each cited sentence comes with its document header (title · source · date) and its chunk. Support is judged on the cited sentence and its header; the chunk is there only to resolve references. Abstentions make no claims and aren't sent.
- **One call per answer.** For each claim the judge returns *supported* (the cited sentences together support everything it states; a comparison or order in time that follows directly from them counts), and for each citation *relevant* (it supports at least part of the claim). A reply that doesn't cover every claim and citation is retried and never recorded.
- **Metrics (ALCE-style):**
  - **Citation recall:** the share of shown claims judged supported.
  - **Citation precision:** the share of shown citations judged relevant.
  - Both are pooled over claims and citations, per system.
  - S − B3 is tested by paired bootstrap on each question's supported share, over questions where both systems make claims.
- **Scope:** B3, S and C1 on each eval split. The tuning split is judged first, per the pre-eval checklist (section 3.7).
  - **Amended: a fixed share of the eval split.** The judge cost more than budgeted: thinking makes each reply about 1,000 tokens, and about 1 call in 6 is a retry. To keep its total under $6, the eval split is judged on **its first 232 of 300 questions, in the committed split list's order**, the same questions for every system. That covers 80% of the questions on which both S and B3 make claims, enough to compare them. The list's order is a seeded hash of question ids, fixed before any run, so the subset can't favour a system. It isn't stratified by type, though: the split's type quotas filled at different points in the list, so the tail holds more temporal questions. The report gives the scope; the remaining 68 questions are left unjudged.
- ~~**Validation by hand labels is deferred.** Until it is done, judge numbers are reported as not yet validated.~~ Done (below). The bar was fixed before labelling: Cohen's κ ≥ 0.6 against about 50 hand-labelled tuning pairs, about 10 of them closing conclusions. If the judge misses the bar, its prompt is revised on the tuning split, at most twice. Agreement is reported either way.
- **The validation sample (amended).** `kb labels` writes the labelling sheet `data/labels/mhr_judge_tuning.md` from the first-pass (`judge-v1`) tuning judge runs named in the run list's `judge_repeats`. The sample is fixed by rule before any label is written:
  - **Pool:** every judged claim of B3, S and C1 on the tuning split (387 claims in 197 answers).
  - **One claim per answer**, so the 50 claims come from 50 different answers.
  - **Order:** a seeded hash of system, question id and claim id.
  - **Quotas:** 25 claims the judge marked supported and 25 it marked unsupported. Each half holds 5 closing conclusions (the last claim of an answer with two or more claims) and 20 other claims. A random sample would hold about 12 unsupported claims, too few to measure agreement on the class that citation recall counts.
  - **Blind:** the sheet shows exactly what the judge saw (the claim, and each cited sentence with its source line and passage) and hides the judge's verdict and the system. The labeller applies the judge prompt's rule for *supported*.
  - **Reported:** Cohen's κ on the 50 claims, and the agreement within each judge verdict. Because the sample is balanced by verdict, κ describes this sample, not the whole pool.
  - **The filled sheet stays local.** It is kept out of the repository; `kb labels` regenerates the blank sheet, so the sample itself is reproducible. The results below are recorded here and in EVAL.md, not rebuilt by `make eval`.
- **Validation result (amended).** The 50 claims were labelled blind by one labeller. Two claims were marked unsure, so the result is reported under every reading of them.
  - **Agreement 80–84%, Cohen's κ 0.60–0.68** (0.67 with the two unsure claims left out). This meets the bar, so the judge prompt is kept unchanged.
  - **Within each verdict:** the labeller agreed with 19 of the 25 *unsupported* verdicts and 21–23 of the 25 *supported* verdicts. Disagreements run in both directions: the judge was stricter on 6 claims and more lenient on 2–4.
  - **Closing conclusions:** all 9 labelled with certainty agree with the judge.
  - **What the labels show about unsupported claims:** they are mostly partly supported. They add a detail, a characterisation ("accuses", "contradicts") or an attribution to a source that isn't among the cited sentences.

**Rejected.** *Gold overlap only:* can't measure per-claim support, and penalises valid non-gold citations. *Judge only:* would make every number depend on a model when most can be exact. *Hand audit only:* similar labelling effort, covers only a sample, and isn't repeatable.

### 3.5 Headline metrics fixed in advance

*Amended by section 3.6: answer metrics grade the answer the system shows, after the output gate.*

The ⭐ metrics above are declared now, before any system exists. That prevents choosing, after the fact, whichever metric happens to show a gain.

### 3.6 Provenance: every factual claim cites its source (amended)

**The problem.** The first answer prompt asked for a citation at the end of every explanation sentence. On the tuning split (context v2), the model still left many factual sentences without a valid citation:

| Tuning, answers that don't abstain | B3 | S | C1 |
|---|---|---|---|
| Factual sentences without a valid citation | 21 / 139 (15%) | 17 / 149 (11%) | 11 / 148 (7%) |
| Answers with at least one | 30% | 25% | 16% |

Most are a closing conclusion that combines facts cited just before it ("Thus X reported it before Y did."). Some carry new facts from outside the evidence. Either way the claim doesn't trace to a source, which provenance doesn't allow.

**Decision.**
1. ~~**The prompt asks for it explicitly (`answer-v3`).** Rule 3 adds that a sentence that draws a conclusion from other sentences cites every sentence it relies on. The prompt is otherwise unchanged.~~ **Tried and rejected (see "Prompt revisions" below):** the prompt stays `answer-v2`, and provenance is enforced by the output gate (item 4).
2. **What counts as a factual claim:** every explanation sentence of an answer that doesn't abstain. An abstention's explanation describes the evidence, not the world, so it isn't a factual claim. The test is deterministic: the short answer is the abstention text.
3. **Provenance failure:** a factual claim with no valid citation. It is reported per system, with a target of 0, and replaces the uncited-claim rate, which also counted abstentions. The citation-clean rate is taken over answers that make factual claims.
4. **Output gate:** the answer the system shows keeps only sentences with at least one valid citation, and only their valid citations. An answer left with no sourced sentence is shown as the abstention, so the system never states an answer it can't source. Abstentions are shown as they are. The raw reply keeps everything.
   - **Why a gate:** instructions in the prompt didn't work for this generator (see "Prompt revisions"). A deterministic check on the output holds whatever the model writes, which is how grounding checks are usually enforced in production.
   - **Cost accepted:** a removed sentence is often the closing conclusion. The short answer and the cited facts it rests on remain.
   - **Reported, not hidden:** for each system, the sentences removed (the provenance failures, item 3) and the answers shown as an abstention.
   - **Answer metrics grade the shown answer.** Accuracy, EM and F1, and both abstention rates use the answer the system shows, since that is the system's output; the gate is part of the system. The metrics themselves are the ones section 3.5 declared; only which output counts as the answer is fixed here. Accuracy on the generated answer is reported next to it, as "before the gate". Provenance and citation metrics use the generated reply, because on the shown answer they are zero by construction.
   - **Considered for later:** strict structured output, where the model must give each sentence a non-empty list of handles. It fixes the cause, but it changes the answer format for every system and needs a re-run.
5. **Support is still the judge's job (section 3.4).** A citation shows where a claim points; the judge checks that the cited sentences support it.

**Decided on the tuning split.** The rule for adopting a revised prompt was fixed before running it. Adopt it if provenance failures fall for both B3 and S, and neither system's paired 95% CI on accuracy (revised − v2) lies entirely below zero. At most two prompt revisions are tried. If one is adopted, the eval answers of every LLM-based system are re-run with it. Retrieval is unchanged, and the `answer-v2` runs stay committed.

**Prompt revisions (tuning, both rejected).** Change in answers with a provenance failure, against `answer-v2`, with paired 95% CIs:

| Revision | What it added | B3 | S | C1 |
|---|---|---|---|---|
| 1 (`answer-v3`) | a clause in rule 3: a conclusion cites every sentence it relies on | +10.0 [+3, +17] | +4.0 [−3, +11] | +16.0 [+5.3, +26.7] |
| 2 (`answer-v4`) | a separate rule: every sentence needs a handle, the last too; never write one without; the same in the format line | +5.0 [−4, +14] | +14.0 [+5, +23] | +17.3 [+6.7, +28] |

Both made provenance worse; accuracy didn't move outside noise. In revision 2, 28 of S's 31 unsourced sentences were a closing "Thus… / So… / Both…" sentence. Telling this generator about conclusions makes it write more of them, still without handles. Instructions in the prompt therefore can't enforce provenance for this generator.

**Rejected.** *Measure only:* the judge would score unsupported conclusions, but they still wouldn't point to a source. *Treat a conclusion as citing everything the answer cites:* it would turn a missing citation into an assumed one. *Flag but still show unsourced sentences:* the shown answer would still contain claims that don't trace to a source.

### 3.7 Pre-eval checklist (amended)

Before every eval run, on that benchmark's tuning split, with the frozen settings:
1. **Read wrong answers.** About 20 per LLM-based system, each sorted by cause: missing evidence, wrong reasoning, wrong abstention, or a format or scoring issue. A cause the metrics treat unfairly is fixed on the tuning split, recorded in an ADR, and never fixed after the eval run.
2. **Check each hard requirement against the tuning outputs:** provenance (section 3.6), evidence from 2+ documents, and a rebuild from raw outputs alone.

**Why:** the audits check that numbers are computed as the rules say. They can't show that a rule is unfair to a reasonable answer, or that an output breaks a requirement. Two issues were found only after the first MultiHop-RAG eval run: multi-part yes/no answers that exact match scores wrong, and uncited conclusions. Both were visible on the tuning split.

---

## 4. Significance testing

**Decision.**
- **Paired bootstrap** (10,000 resamples over questions) gives a 95% confidence interval on the difference S − B3 for each headline metric, and on S − (S−x) for each ablation.
- **McNemar's test** for per-question binary accuracy, S vs B3.
- Only these **pre-declared comparisons** are tested, to limit false positives from many comparisons. Confidence intervals are reported whether or not a difference is significant.

**Why.**
- **Paired:** every system answers the same questions. Comparing per question removes variation from question difficulty, so a real gain is detectable with fewer questions than comparing two overall averages.
- **Bootstrap:** it makes no assumption about the metric's distribution. That suits bounded or binary metrics (accuracy, coverage) and small samples, where a t-test's normality assumption is weak.
- **McNemar's:** the standard paired test for "system A right / system B wrong" counts on the same items.
- **Why test at all:** with 300 questions, a 3-point difference can be luck. A CI that excludes zero is what makes "S improves on B3" a defensible claim.

---

## 5. Label noise

- Exclusion rules are fixed in advance (section 1.6).
- ~~Failure analysis tags each miss as a **system error** or a **label error**, and the observed label-error rate is reported.~~ **Amended:** the failure analysis reports the label effects that act on every system alike: comparison and temporal questions labelled other than Yes or No, with accuracy also reported without them (section 3.3), and two-part yes/no questions that carry a single label. A per-answer review that tags each incorrect answer as a system or a label error, and reports the rate, is a next step in EVAL.md.
- Label noise affects every system equally on the same questions, so comparisons stay valid even though absolute scores are lowered.

---

## 6. Reproducibility

- Temperature 0 for every LLM call.
- Stage outputs can resume after a stop and are keyed by a config hash, which covers models, prompts and parameters. There is no separate response cache (amended by ADR-0004).
- Raw outputs per system and question are stored as JSONL (retrieved ids, assembled context ids, short answer, cited explanation, judge verdicts).
- **`make eval`** rebuilds all metrics and tables from raw outputs **without API keys**. ~~**`make eval-live`** regenerates the raw outputs.~~ Superseded: the committed raw outputs are the reproducible record, and `kb eval` and `kb judge` regenerate any run (ADR-0004 section 8).
- Subset id lists, seeds, configs and dataset checksums (`scripts/datasets.sha256`) are committed.

---

## 7. Budget implication

The estimate is about **14,000 LLM calls (about 70M tokens)** including tuning iterations, which is beyond free tiers. The generator, judge and embedding choices, and how the budget is met (paid small models, provider credits, or local models), are decided in the models ADR.

---

## Amendment to ADR-0001

ADR-0001 stated that abstention is measured on both benchmarks, using MuSiQue-Full's unanswerable twins. Section 1.5 shows those twins are invalid in a pooled corpus (2,417 of 2,417 leak). **MuSiQue is evaluated on answerable questions only, and abstention is measured on MultiHop-RAG null queries only.**

## Consequences

**Positive**
- Every reported number is reproducible from committed ids, seeds, configs and raw outputs.
- Each core property has a direct measurement: all-evidence coverage (multi-document retrieval), per-claim support (provenance), and a fair, significance-tested comparison (the gain over baselines).
- Floor and ceiling rows make the size of any gain interpretable.

**Negative**
- The LLM judge adds cost and a model dependency (mitigated by validation, caching and limited scope).
- Abstention is measured on one benchmark only.
- 300 and 200 eval questions can't resolve gains of a couple of points.

## Open questions

- ~~The canonical-label mapping for MultiHop-RAG near-synonyms.~~ Decided in section 3.3: no mapping.
- Judge and generator model choice, and budget: models ADR.
- The ablation list and the short list of tuning decisions: method ADR.
- ~~Building the about 50 hand-labelled judge-validation pairs.~~ Done (section 3.4): κ 0.60–0.68.
