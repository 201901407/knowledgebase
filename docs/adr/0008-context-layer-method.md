# ADR-0008: The context layer (system S)

- **Status:** Accepted. The split prompt's wording is the one tuned item (section 7).
- **Depends on:** [ADR-0003](0003-evaluation-protocol.md) (S vs B3, ablations, fairness rules), [ADR-0005](0005-models-and-budget.md) (generator, budget), [ADR-0006](0006-retrieval-models-and-runtime.md) (models, driver, tuning scope) and [ADR-0007](0007-baselines-and-context-assembly.md) (B3's retrieval, context assembly, measured failure modes)

## Context: what S has to fix

Measured on the MultiHop-RAG tuning split with the adopted B3 (128-token chunks, `bge-reranker-large`, 2,048-token budget):

- All-evidence coverage falls with the number of articles a question needs: 54% for 2 articles, 11% for 3, 0% for 4.
- Of the 90 gold facts missing from B3's contexts:

  | Where the fact's chunk was lost | Share |
  |---|---|
  | Never retrieved; its article isn't in the context | 29% |
  | Never retrieved; another chunk of its article is in the context | 17% |
  | Retrieved by BM25 or dense, lost in fusion (fused rank > 50) | 11% |
  | Reranked, but scored below the budget cut | 43% |

- Capping chunks per article on B3's ranked lists **lowers** coverage (30.7% uncapped → 25.3% at 2 per article). A third of found facts sit in their article's 2nd or later chunk, and freed slots are refilled from needed articles only 14% of the time. Diversity by article is a symptom fix, not a cause fix.
- **Diagnosis:** one query serves several information needs. The single search is dominated by the strongest need (never-retrieved buckets), and the reranker scores every chunk against the whole question, so a chunk that fully answers one need looks only partly relevant (the scored-too-low bucket).

## Principle: LLM for language, rules for everything else, rules check the LLM

The LLM is used only where language understanding is required. Every other step is deterministic, and rules validate the LLM's output. When the LLM fails, S falls back to B3's behaviour, so a bad LLM step can't make S worse than its fallback.

## 1. Splitting the question into needs (decided)

| Step | Who | What |
|---|---|---|
| Split | **LLM**: one call to the ADR-0005 generator, temperature 0 | Returns JSON with 1–4 short search queries, one per information need |
| Check | **Rules** | Cap at 4 and drop duplicates. **Anchor check:** every quoted span, named source and date in the question must appear in at least one need; a rule adds a need for any the LLM dropped. The original full question is always kept as an extra query. |
| Fallback | **Rules** | Unparseable or empty output → the original question only (B3's single query) |

**Why**
- An LLM split works for any question style (MultiHop-RAG's templated news questions and MuSiQue's compositional chains alike); it is the standard approach in multi-hop retrieval.
- Decompositions are known to drop entities. The anchor check catches that deterministically, using only generic surface features (quotes, capitalised names, dates), not dataset templates.
- Keeping the original question means a poor split never loses what B3 would have found.
- **Cost:** one extra LLM call per question (about 300 input and 100 output tokens). It is recorded and reported with S's results.

**Rejected.** *Rule-only splitting* (patterns such as "according to *Source*"): fits MultiHop-RAG's templates only, which breaks the no-dataset-specific-rules guardrail. *Paraphrasing the whole question:* doesn't separate the needs, so the strongest need still dominates.

## 2. Retrieval and scoring per need (decided)

### Decision

- **Each query (every need, plus the original question) runs B3's retrieval pipeline unchanged:**
  - BM25 top 50 and exact dense top 50 on the same index;
  - merged by RRF (k = 60);
  - the fused top *d* reranked by the same cross-encoder (ADR-0007).
- **The reranker scores each chunk against the query that retrieved it**, not against the whole question. This is the one change in this step.
- **Per-query rerank depth *d* ∈ {20, 50},** chosen on the tuning set by the rule below.

### Why

- **Clean attribution.** S differs from B3 only in the split, the per-need scoring and how the budget is shared. Search settings, fusion and models are inherited. So a gain can't come from a different search setup, and each S component can be ablated on its own.
- **Quality first, cost reported.** With *k* queries, S reranks *k* × *d* pairs per question, against B3's 50. The goal is the best context layer, not one held to the baseline's compute. Extra compute is spent only where it measurably helps, and S's reranking and LLM cost are reported next to B3's.
- **Why depth is worth testing.** Each query gets about 4 of the roughly 16 context slots. In B3's whole-question merged list, needed chunks sit deep: 71% are within rank 20, 94% within rank 50, and 13% of the needed chunks in B3's contexts came from ranks 21–50. So 20 would be too shallow for B3. Focused queries should rank their chunk higher, which is the premise of splitting, so 20 may be enough for S. That is measured, not assumed.

### Depth rule, fixed before running

On the MultiHop-RAG tuning split (retrieval-only, reusing one recorded split), S runs at *d* = 20 and *d* = 50.
- **Use 20 unless 50 covers at least 3 more questions (about 4 points) of the 75 answerable ones.**
- Smaller gaps are within noise at this size, and don't justify 2.5× the reranking.

### Result: *d* = 20

Tuning split, 75 answerable questions. One recorded split (plan-v2) serves both runs. All S records were cross-checked by an independent re-implementation of the round-robin, fusion and ranking arithmetic and the coverage rule, with no discrepancies.

| | B3 | S, *d* = 20 | S, *d* = 50 |
|---|---|---|---|
| All-evidence coverage | 30.7% | **46.7%** | 46.7% |
| Evidence recall | 58.6% | 71.1% | 74.3% |
| Reranked pairs per question | 50 | about 69 | about 172 |
| Time for 100 questions (Apple GPU) | 5.1 min | 6.6 min | 16.9 min |

- **Decision: *d* = 20.** Depth 50 covers the same 35 questions, so the rule (50 only with at least 3 more) keeps 20. It costs about 1.4× B3's reranking, against 3.4× at depth 50.
- Depth 50 does recover 3.2 more points of evidence recall. That is noted, but it doesn't complete any additional question's evidence.
- The S − B3 gain on the tuning split: +16.0 points all-evidence coverage (paired bootstrap 95% CI [+6.7, +25.3]); S gains 13 questions and loses 1. These are tuning-set figures on the questions S was developed on, so the eval split is the real test.

**Rejected.** *Compute-matched reranking* (each query reranks only its top ⌈50 / *k*⌉, so S does no more reranking than B3): a fixed compute cap, rather than measured value, would decide S's depth.

## 3. Sharing the budget across needs (decided)

### Decision

- **Round-robin over the queries' reranked lists:** each need's best chunk in turn, with the original question last; then each one's second best; and so on.
- A chunk already in the context is skipped. A chunk that doesn't fit in the remaining budget is skipped, and filling continues. Filling stops when every list is exhausted.
- The budget is counted exactly as for B3 (ADR-0005 section 2.6). The context uses B3's format (ADR-0007 section 4: each document once, in the order its first chunk was picked) under the same answer prompt (ADR-0003 section 2.3).

### Why

- **Every need is guaranteed a share of the context** (about 4 of the roughly 16 slots with 3–4 queries), so a weaker need can't be crowded out by the dominant one. That is the measured failure.
- **Scores are compared only within one query's list.** Reranker scores from different queries aren't comparable: a query that matches strongly scores high everywhere. Pooling by score would let the strongest need dominate again.
- **No new knob.** The order of turns follows the split, and the original question goes last as a safety net, not a leader.
- **Duplicates help.** A chunk found by two needs takes one slot, and the space goes to the next candidate.

**Rejected.** *Pool all candidates and sort by reranker score:* scores across queries aren't comparable, so the dominant need returns. *Quotas weighted by score:* the same comparability problem, plus a weighting knob.

### Consequence: every remaining miss has a location

Because each need is guaranteed slots, a gold fact still missing from S's context failed at an identifiable step. EVAL.md's failure analysis reports this split:

| Where the miss happened | Meaning | Component |
|---|---|---|
| No generated need covers the fact | the split missed a part of the question | splitting (section 1) |
| A need covers it, but its chunk isn't in that query's reranked list | the focused search didn't surface it | retrieval (section 2) |
| It's in the list, but below that need's share of the context | not enough room | budget sharing (this section) |

Which need "covers" a fact is judged on the generated need's text against the gold fact's article and content. The exact matching rule is fixed with the failure-analysis code, before the eval run.

**The rule (fixed before the eval run).** Each gold fact missing from the context (by the coverage rule, ADR-0007 section 5) is placed by the first test that holds:
1. **Budget sharing:** the fact is in some query's reranked list but not in the context.
2. **Retrieval:** no list has it, but a need *names the fact's document*, meaning it contains the document's source or title as whole words, ignoring case, punctuation and spacing (the same test as an anchor being covered, section 8).
3. **Splitting:** no list has it, and no need names its document.

"Needs" here are the LLM needs and the rule need. The original question names every document, so counting it would leave the splitting row empty by construction.
- The test is on names, not content. MultiHop-RAG questions identify each fact by its source, and MuSiQue facts by the paragraph's title entity, so a need that names the document was aimed at it. A content-overlap test would need a similarity threshold, which is one more knob.
- **Known limitation:** a need that names the right source but asks for a different fact from it counts as aimed at the fact, so it is placed under retrieval, not splitting.
- On MuSiQue, a second-hop paragraph is usually named by an entity the question doesn't contain, so those misses land under splitting. That is the sequential limitation (section 4) showing up where expected.

## 4. No coverage check or re-search (decided)

### Decision

S does **not** check whether each need was found, and does not search again. It retrieves once per query and assembles the context.

### Why

- **Failures stay visible.** If S needed a rescue step, the cause would be in the split or the per-need scoring, and a re-search would hide it from the failure analysis (section 3). Keeping one pass means every miss is attributed to the component that caused it.
- **No threshold knob.** A "need not found" test would need a reranker-score threshold tuned on the tuning set: one more knob, and its value would depend on whether scores separate found from unfound needs, which isn't known.
- **The fix belongs upstream.** If the analysis shows needs going unfound, the response is a better split or better per-need retrieval, not a second pass on top.

### Accepted limitation: sequential questions

The split produces all needs up front, so it suits **parallel** questions, whose needs are independent (most of MultiHop-RAG: what source A reported, and what source B reported). It is weaker for **sequential** questions, where one need depends on another's answer (much of MuSiQue: "the spouse of the director of *X*"). The second need's search can't name the director until the first is answered.
- The original question is still searched, so S keeps B3's single-query view of such questions.
- MuSiQue is the untouched transfer test (ADR-0006 section 6). Its results and failure analysis report this effect by hop type, rather than S being tuned to hide it.
- Iterative retrieval (answer the first need, then search for the next) is the main next step, listed below.

## 5. Answer step (decided)

S answers exactly as B3 does: the same generator (ADR-0005), prompt, decoding settings and 2,048-token budget (ADR-0003 section 2.3). Only the chunks in the context differ.

## 6. Abstention and citation checks (decided)

- **No S-specific abstention or citation logic.** Like every system, S abstains through the shared prompt ("Insufficient information."). Its citations pass the shared deterministic check: a cited sentence must be in the context (ADR-0002 section 3).
- With no coverage check (section 4), there is no S-only "need not found" signal to abstain on. That keeps abstention behaviour comparable between S and B3.
- **Uncited conclusion sentences** are handled by evaluation, the same for every system, not by S. The citation judge assesses every explanation sentence, and uncited ones are judged against all the sentences the answer cites. A hand-written exemption rule was considered and rejected: it can check a sentence's form (no new names, numbers or dates) but not its truth, so a wrong conclusion that reuses cited names would pass. Recorded as an amendment to ADR-0003 section 3.4.

## 7. Ablations and tuning list (decided)

### Ablations

Each removes exactly one part of S. All except the generation-side one are retrieval-only, scored on context metrics (ADR-0005 section 4). They reuse S's recorded split, so none makes an LLM call.

| Ablation | What's removed | Tests | How it's computed |
|---|---|---|---|
| **S − per-need scoring** | Each query's candidates are reranked against the whole question | the scored-against-the-wrong-thing diagnosis (43% of B3's misses) | re-reranking; GPU only |
| S − round-robin | All queries' reranked candidates are pooled and sorted by reranker score | whether fair sharing matters | re-assembly from S's recorded lists |
| S − original question | The original-question query is dropped | whether the safety net helps or dilutes | re-assembly from recorded lists |
| S − anchor check | Rule-added needs are dropped | whether the rules add anything over the LLM | re-assembly from recorded lists |
| **Generation-side** (MultiHop-RAG, end to end) | The retrieval ablation with the largest all-evidence drop on the tuning set, chosen before the eval run | the component's effect on answers, not just contexts | 300 answer calls (budgeted in ADR-0005) |
| *Optional:* S − LLM split | Needs come from the anchor rules only | whether the LLM is needed at all | new searches; run only if time allows once everything else is verified |

The brief needs only one ablation. These were kept because three of them are free and the per-need scoring ablation tests the main diagnosis directly.

How the ablations are run:
- Each is recorded as its own system, `S-<name>` (for example `S-round-robin`), with S's settings otherwise unchanged.
- The re-assembly ablations read the recorded lists of the S run with the same settings, so they can't drift from it.
- *S − original question* keeps the original question when it is the only query: that happens when the split reply was unusable and S fell back to the question alone. Without it nothing would be searched, and that wouldn't be removing a safety net.
- The pooled ablation (*S − round-robin*) ranks each chunk at its best reranker score across the queries; ties go by chunk id.

### Result on the tuning split; generation-side ablation chosen

75 answerable tuning questions, depth 20. All runs were cross-checked by an independent re-implementation, with no discrepancies.

| System | All-evidence coverage | Change vs S | Evidence recall |
|---|---|---|---|
| S | 46.7% | | 71.1% |
| S − per-need scoring | 37.3% | **−9.3** | 61.9% |
| S − round-robin | 42.7% | −4.0 | 66.4% |
| S − original question | 44.0% | −2.7 | 69.6% |
| S − anchor check | 46.7% | 0.0 | 71.1% |

**Decision: the generation-side ablation is S − per-need scoring**, the largest all-evidence drop. That supports the diagnosis that B3 scored candidates against the wrong text.
- The anchor check adds nothing to coverage on the tuning split.
- It is kept in S anyway: S was fixed before the ablations ran, and dropping it now would be a choice made on these results. The eval ablation reports whether it helps there.

### Tuning list

1. **The split prompt's wording**, iterated on the MultiHop-RAG tuning split only, with at most 3 recorded revisions.
2. **Per-query rerank depth** (20 or 50), by the rule in section 2.
Nothing else is tuned. Chunk size, models and depths are inherited from B3 (ADR-0007), and S has no thresholds.

## 8. Anchors (implementation rule, fixed before any S run)

An **anchor** is a span of the question that a search must not lose. Anchors are found deterministically, by generic surface features only:
1. **Quoted spans:** text inside `"…"`, `“…”`, `‘…’` or `'…'`. A single quote counts only at a word boundary, so possessives like *Beyoncé's* aren't quotes.
2. **Dates:** a month name with an optional day and year (*October 6, 2023*, *December 2023*), an ISO date, or a standalone 4-digit year from 1900 to 2099.
3. **Names:** a run of capitalised words (letters, digits, `&`, `-` and `'` allowed inside a word), skipping the question's first word. Short connector words (*of*, *the*, *for*, *de*, *del*, *da*, *di*, *du*, *la*, *le*, *van*, *von*) are allowed between capitalised words. *And* is not a connector: in questions it joins separate names (*TechCrunch and The Verge*) far more often than it sits inside one. A possessive (*'s*, *’s*, or a bare apostrophe after *s*) ends a name and is dropped: *Taylor Swift's* → *Taylor Swift*; *Buffalo Bills'* → *Buffalo Bills*; *Australia's Davis Cup* → *Australia* and *Davis Cup*. Capitalised adjectives (*European*, *Roman*) also become anchors. A generic rule can't tell them from names without word lists, and the S − anchor check ablation measures whether the rule helps overall. Spans already inside a quoted span or date aren't counted twice.
4. **Order and duplicates:** anchors are listed in question order, and repeats (ignoring case) are dropped.

- An anchor is **covered** if some generated need contains it as whole words, ignoring case, punctuation and spacing. So *The Independent Life and Style* covers *The Independent - Life and Style*. Only needs that are searched as needs count: repeats, and a need that just copies the original question, are dropped first. Otherwise a split that echoes the question would switch the anchor check off.
- All uncovered anchors are joined, in question order, into **one rule-added need**: a keyword query, so the LLM's omissions add at most one query.
- **Revision (plan-v2), made on the tuning splits before any S result was scored:** the first version treated *and* as a connector and compared anchors as exact substrings. That produced spurious rule needs in 13 of 100 tuning questions (fused names such as *TechCrunch and The Verge*, and sources rewritten without a hyphen).
- The detector and the covered test are unit-tested on both benchmarks' question styles before any S run.

## Potential optimisations (not built)


- **Iterative retrieval for sequential questions.** Resolve the first need's answer (for example, the director's name), then search for the dependent need with it. This is the IRCoT-style loop. It costs one or more extra LLM calls per question and is the natural extension if MuSiQue's failure analysis shows bridge needs going unfound. It is not built now. MultiHop-RAG has almost no sequential questions to tune it on, and tuning it on MuSiQue would spoil MuSiQue as the untouched transfer test (ADR-0006 section 6). If it is attempted later as a stretch goal, it needs its own tuning questions, kept separate from MuSiQue's eval split, and an ADR recording that decision first.

- **Skip the split for single-need questions.** A rule could detect questions with one named entity and no comparison or temporal connective, and send them straight to B3's single search, saving the LLM call. Nearly every question in both benchmarks is multi-need, so the saving here would be small. It matters for production traffic, where many questions are simple.
