# ADR-0005: Models, tokenizer and evidence budget

- **Status:** Accepted (amended by [ADR-0006](0006-retrieval-models-and-runtime.md#amendment-to-adr-0005)). The generator was chosen by the pre-declared experiment in section 2. The embedding model and reranker are decided in ADR-0006.
- **Depends on:** [ADR-0002](0002-document-chunk-model.md) (chunks, headers, sentence handles), [ADR-0003](0003-evaluation-protocol.md) (systems, tuning split, metrics), which this ADR amends, and [ADR-0004](0004-tech-stack.md) (OpenAI-compatible `LLM` interface, resumable stage outputs)
- **Evidence:** `scripts/measure_tokens.py`; generator-selection runs under `runs/{mhr,musique}/C1-*` (section 2.5), scored by `kb score`

## Decision summary

| Area | Decision |
|---|---|
| Tokenizer | **`o200k_base`** (tiktoken), for every chunk-size and budget count. Go port pinned, BPE files embedded (no download at run time). |
| Evidence budget | **2,048 tokens per question**, headers included, the same for every LLM-based system |
| C1 (oracle) context | **The gold chunks** (chunks overlapping gold evidence), not whole articles. Defined on answerable questions only. |
| Generator | **`openai/gpt-oss-20b`**, reasoning effort `low`, chosen over gpt-oss-120b by a pre-declared experiment on the tuning set (section 2) |
| Second generator | ~~A Qwen model of similar size to the chosen generator, used only to re-run the main comparison (S vs B3) on MultiHop-RAG~~ **Dropped** (amended, section 3) |
| Judge | **`qwen/qwen3.8-27b` on Groq**: a different model family from the generator, validated against hand labels (ADR-0003 section 3.4). Amended; was Gemini Flash. |
| Providers | Groq free tier for development and generator selection; paid per-token APIs for the frozen eval runs |

## Context

### Decision drivers

| # | Driver | Why it matters |
|---|---|---|
| D1 | **The context must be the bottleneck, not the generator** | If the generator fails even with perfect evidence, better context can't show up as better answers, and generator errors get misread as context-layer errors |
| D2 | **Little parametric knowledge of the corpus** | A model that remembers the late-2023 news answers from memory, which hides the effect of retrieval (B0 measures this) |
| D3 | **Reproducible for years** | Open-weights models, pinned and served by several providers, can be re-run even if one provider drops them. Vendor-only models get deprecated. |
| D4 | **Fair comparisons** | Every LLM-based system uses the same generator, prompt, decoding settings and evidence budget (ADR-0003 section 2.3) |
| D5 | **Low cost** | The full evaluation and confirmation run should cost a few dollars |

## 1. Tokenizer and evidence budget

### 1.1 Measured sizes

Measured with tiktoken `o200k_base` and ADR-0002 paragraph-aware packing (`scripts/measure_tokens.py`). `cl100k_base` counts are within 1%.

| | MultiHop-RAG | MuSiQue (dev pool) |
|---|---|---|
| Corpus | 609 articles, 1.38M tokens | 17,629 documents, 2.24M tokens |
| Question tokens | mean 57, max 144 | mean 21, max 55 |
| Chunks at 256-token target | 6,609 (mean 209 tokens) | 20,696 (mean 108) |
| Header per chunk | mean 30 tokens | title only |
| Gold chunks + headers per question, 128 target | p50 347, max 615 | p50 314, max 1,347 |
| Gold chunks + headers per question, 256 target | p50 601, p90 984, max 1,145 | p50 347, max 1,339 |
| Gold chunks + headers per question, 512 target | p50 1,281, p99 2,102, max 2,126 | p50 489, max 1,757 |

### 1.2 Why 2,048 tokens

- It holds **every** question's complete gold evidence at 128 and 256 targets in both benchmarks, and about 99% at 512. The few MultiHop-RAG queries that need up to 2,126 tokens at 512 are a real weakness of large chunks, which the chunk-size choice (ADR-0002) will reflect.
- At the 256 target it is about **3.4× the median need**. Retrieval systems have room to include a few wrong chunks and still fit all the evidence.
- It is tight enough that systems still differ. With a much larger budget, nearly every system would get the evidence in, and coverage differences would disappear.

### 1.3 Why `o200k_base`

- A fixed public tokenizer keeps every budget identical across systems and generators (D4). Billing uses each provider's own reported usage, which is logged separately.
- The gpt-oss family uses `o200k_harmony`, which is `o200k_base` plus chat-format special tokens. Budget counts therefore match the text the candidate generators actually read.

## 2. Generator: chosen by experiment

### 2.1 Question

What the generator has to do is narrow: read at most about 2.4k tokens of supplied evidence, combine facts across documents, give a short answer in the benchmark's label format, cite sentence handles, and abstain when the evidence doesn't answer the question. Is a 20B model enough for that (D1), or does it become the bottleneck?

A smaller model is preferred **if it is sufficient**. It remembers less of the corpus (D2) and is cheaper to reproduce (D3, D5). But it must not limit what the context layer can show (D1).

### 2.2 Experiment

| | |
|---|---|
| Candidates | `openai/gpt-oss-20b` and `openai/gpt-oss-120b` on Groq. Same family and training recipe, so size is the only difference. |
| Questions | The ADR-0003 tuning set, **answerable questions only**: 75 MultiHop-RAG (25 each of inference, comparison, temporal) and 50 MuSiQue (train). Null queries have no gold evidence, so C1 isn't defined for them. |
| Context | C1: the gold chunks at the 256-token target, with ADR-0002 headers and sentence handles, in a fixed order (by document id, then position) so hop order isn't revealed |
| Prompt | The shared answer-and-citation prompt (version recorded in the config hash) |
| Decoding | Temperature 0, fixed seed, reasoning effort `low`, the same token limit for both models |

### 2.3 Metrics

- **Answer accuracy** over all 125 questions. MultiHop-RAG uses exact match after lower-casing and stripping punctuation (ADR-0003 section 3.3). MuSiQue uses exact match with aliases (official normalisation). MuSiQue F1 is also reported.
- **Citation-clean rate:** the output parses, cites at least one handle, every handle exists in the context, and every explanation sentence carries a citation.
- **Format compliance**, the **wrong-abstain rate** (says "insufficient information" although the evidence is there), tokens and latency.

### 2.4 Decision rule (fixed before any run)

> Use **gpt-oss-20b**, unless gpt-oss-120b is at least **5 points higher** on answer accuracy **or** on citation-clean rate.

Paired bootstrap 95% CIs on both differences are reported. With 125 questions they are wide (roughly ±8–10 points), so this rule mostly protects against a clear sufficiency gap. That is the intent: we want to rule out a generator bottleneck, not to rank the two models finely.

If both candidates fail on format (citation-clean rate below 80%), the prompt is revised on the same tuning questions and the experiment is re-run. The revision is recorded.

### 2.5 Results

Run on Groq's free tier: 125 questions per model, 0 truncated replies, and every reply followed the format.

| | gpt-oss-20b | gpt-oss-120b | 120b − 20b (95% paired bootstrap CI) |
|---|---|---|---|
| **Answer accuracy** (125) | 65.6% | 68.8% | +3.2 pts [−4.0, +10.4] |
| **Citation-clean rate** (125) | 72.8% | 62.4% | **−10.4 pts** [−19.2, −1.6] |
| Citations to text not in the context | 0% | 0% | |
| Uncited explanation sentences | 15.7% | 18.3% | |
| Wrong-abstain rate (evidence was present) | 12.8% | 11.2% | |
| Mean tokens per call: input / output (reasoning) | 922 / 120 (51) | 922 / 139 (61) | |

**Decision: gpt-oss-20b.** Neither condition of the rule is met: 120b's accuracy gain is below 5 points (and its interval includes zero), and its citation-clean rate is lower, not higher.

Per benchmark, reported because the pooled rule hides it:

| | Accuracy, 120b − 20b | Citation-clean, 120b − 20b |
|---|---|---|
| MultiHop-RAG (75) | −1.3 [−10.7, +8.0] | −21.3 [−33.3, −9.3] |
| MuSiQue (50) | **+10.0** [0.0, +20.0] | +6.0 [−6.0, +18.0] |

On MuSiQue, where answers need chained reasoning across paragraphs, the larger model is ahead by a margin at the edge of significance. The pre-declared rule is pooled, so the decision stands, but this is the main risk of the choice.

**What the runs also showed (the same for both models):**
- **Some wrong answers are label errors.** Both models abstained on the same 10 MuSiQue questions. In the ones inspected, the gold paragraphs don't support the gold answer. For example, the evidence for "the county of Matt Macri's birthplace" describes Indianola, not Des Moines, and another question's evidence never states the language asked about. This is the label noise documented in ADR-0001.
- **Uncited sentences are mostly conclusions** ("These statements are consistent with each other."), which combine cited facts but carry no handle themselves. Whether such sentences must cite is settled before the main evaluation (prompt or metric), and both models were scored the same way here.

**Revisit triggers.** The experiment is re-run (about 30 minutes, free tier) if:
1. the shared answer prompt changes in a way that affects answers or citations (a new `prompt_version`), or
2. in the main evaluation, MuSiQue C1 accuracy with gpt-oss-20b is the bottleneck: the B3-to-C1 gap is small while C1 itself stays low, the pattern D1 warns about.

**Post-run correction.** The runs first recorded sentence spans as UTF-8 byte offsets instead of the character offsets ADR-0002 requires (3,102 of 3,376 MultiHop-RAG spans differed). The model input did not depend on offsets. Each recorded context was rebuilt with the corrected code, checked to match the original chunk ids, evidence tokens and every sentence's byte span, and only then were its offsets replaced with code-point offsets. An independent Python check confirmed every converted span slices to the same text. The scores above are from the corrected records.

### 2.6 Implementation choices made with this experiment

These details weren't fixed by earlier ADRs; they are fixed here and apply to every later run.

- **Offsets** on disk are Unicode code points (what Python's `text[start:end]` uses), end exclusive. This is ADR-0002's "character offsets" made precise.
- **Chunk bounds:** the maximum chunk size equals the target and there is no minimum. This resolves ADR-0002's open question on min/max bounds. Exception: a single sentence over the target stays whole ([ADR-0006](0006-retrieval-models-and-runtime.md#7-oversized-sentences-stay-whole)).
- **Budget accounting:** the evidence budget counts each chunk's text, plus each document's header once ([ADR-0007 section 4](0007-baselines-and-context-assembly.md#header-once-per-document-amended-context-format-v2); v1 counted the header with every chunk). Formatting (the `Source:` label and `[S#]` handles) isn't counted; it is the same for every system.
- **MuSiQue tuning documents** are pooled from the train file by ADR-0002's rule (unique paragraphs per title, in order of first appearance). Used only by the generator-selection experiment ([ADR-0006](0006-retrieval-models-and-runtime.md#6-tuning-scope-multihop-rag-only)).
- **Question ids:** MultiHop-RAG has no ids, so each query's id is `mhr-q-` plus 10 hex characters of SHA-256 of its text (all 2,556 query texts are unique). MuSiQue keeps its own ids.
- **Splits** (`kb split`, id lists in `data/splits/`):
  - A null MultiHop-RAG query has no evidence articles, so each forms its own group.
  - The MultiHop-RAG tuning set also takes at most one query per group, for variety.
  - MuSiQue is first reduced to one question per final sub-question, then stratified by hop type over that reduced pool. Otherwise the deep-hop quotas can't be met: dev has only 11 distinct final steps across its 95 4hop3 questions. The resulting MuSiQue eval set is 147 2-hop, 31 3hop1, 6 3hop2, 11 4hop1, 3 4hop2 and 2 4hop3 questions. Whether to keep that mix is reviewed before the main evaluation.
- **Answer normalisation:** MuSiQue uses the official script's ASCII punctuation set. MultiHop-RAG strips all Unicode punctuation, since news text and model output use curly quotes and non-ASCII hyphens. F1 is reported for MuSiQue only.
- **Scoring re-parses the raw reply** each time, so a parsing change never needs new model calls.

## 3. Second generator and judge

- **Second generator: dropped (amended).** ~~The main comparison (S vs B3) is re-run on MultiHop-RAG with a Qwen model of similar size to the chosen generator.~~ It would have tested whether the gain holds for a second model family. It isn't required to show the gain: every system already shares one generator, so the S vs B3 comparison is fair as it stands (D4). It would cost a full generation and scoring pass for both systems. Whether the gain holds for other generators is reported as untested in EVAL.md.
- **Judge: `qwen/qwen3.8-27b` on Groq (amended).** It is a different family from the generator (gpt-oss), and with the second generator dropped no system's answers come from Qwen, so it never grades its own family's output. It is served by the same provider and API as the generator, so the existing `LLM` client is reused with no second account. ADR-0003 section 3.4 has the full judge specification.
  - **Rejected:** `openai/gpt-oss-120b`, also on Groq: the same family as the generator, which risks favouring that family's writing. ~~`gemini-3.6-flash`~~, the earlier choice: its free tier allows 20 requests per day against about 1,100 needed, and it would add a second paid provider for no gain in judging.
  - **Risk:** Groq lists the model as *preview*, so it can be withdrawn at short notice. Reported numbers don't depend on it: verdicts are stored and `make eval` never calls the judge. Only re-judging from scratch would need a substitute model, which would then be re-validated.

## 4. Budget

Estimated from the measured sizes above, assuming about 300 instruction tokens and 150 output tokens per call. The experiment measured 221 instruction tokens and 120–139 output tokens (including reasoning), so the estimate is slightly conservative:

| Part | Calls | Input tokens |
|---|---|---|
| Generation: B3 and S on both benchmarks | 1,000 | 2.4M |
| C1 (gold chunks) | 500 | 0.45M |
| B0 closed-book | 500 | 0.17M |
| S planning steps (about 1.5 per question) | 750 | 0.22M |
| Judge: S, B3 and C1 (one call per answer) | 1,500 | 1.35M |
| Generation-side ablation (MultiHop-RAG) | 300 | 0.72M |
| Prompt tuning and generator selection | 400 | 0.6M |
| **Total** | **about 4,950** | **about 5.9M input + 0.5M output** |

At current gpt-oss-20b prices (about $0.05 per 1M input tokens), the main evaluation costs **under $1**. The confirmation run and the judge together add **a few dollars**; the judge's thinking makes its replies about 1,000 tokens each, at $0.80 / $4.00 per 1M tokens. **Measured (amended):** the judge cost more than estimated, because about 1 call in 6 is a retry and a strict-JSON pass over the tuning split was rejected (ADR-0003 section 3.4). To stay under $6 for the judge, the eval split is judged on a fixed 232 of its 300 questions (ADR-0003 section 3.4, *Scope*). Doubling every prompt and output assumption raises the total by about 40%.

The budget above reflects these scope rules, which amend ADR-0003:
- **B1 and B2 are retrieval-only.** They show how much keyword and semantic retrieval each contribute, so they report context metrics, not generated answers.
- **Retrieval-side ablations are scored on context metrics.** Only ablations that change generation run end to end.
- **MuSiQue runs B0, B3, S and C1.** Its job is to show the main gain holds on a second corpus. (Amended: this submission reports MultiHop-RAG; MuSiQue is set up and is the next run, [ADR-0001](0001-benchmark-selection.md#amendment-scope-of-this-submission).)
- **The judge runs once per answer,** with all of that answer's claims in one call.

## Amendment to ADR-0003

- The evidence token budget is **2,048 tokens** (section 1.2).
- **C1 receives the gold chunks**, not "gold articles trimmed to the budget": whole gold articles are a median 5.7k tokens on MultiHop-RAG. C1 is reported on answerable questions only.
- The system scope rules in section 4 above.

## Amendment to ADR-0004

- The CLI gains `kb split` (writes the committed id lists, ADR-0003 section 1.6) and `kb score` (rebuilds metrics from raw outputs, the command behind `make eval`).
- The generator-selection runs (section 2) are committed even though they are tuning runs, because they are the evidence for this ADR.

## Consequences

- Every budget and chunk-size figure is an exact token count, not an estimate.
- The generator choice rests on a measured, pre-declared test, not on reputation or size.
- The first code slice (loaders, split sampler, chunker, C1 context, prompt, LLM client, citation resolver, metrics) is shared by every later system.

## Open questions

- ~~The embedding model and the reranker, and where they run~~: resolved in [ADR-0006](0006-retrieval-models-and-runtime.md).
- ~~The exact Qwen and Gemini Flash versions, pinned when those runs start.~~ Resolved: the judge is `qwen/qwen3.8-27b` (section 3); the second generator is dropped.
