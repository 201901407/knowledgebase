# ADR-0002: Document, chunk and citation model

- **Status:** Accepted
- **Depends on:** [ADR-0001](0001-benchmark-selection.md) (benchmarks), [ADR-0003](0003-evaluation-protocol.md) (metrics that use these spans)

## Decision summary

| Area | Decision |
|---|---|
| Document | MultiHop-RAG: one **article** = one document. MuSiQue: one **Wikipedia title** = one document, its pooled paragraphs grouped together. Text is stored **unmodified**. |
| Chunk | **Paragraph-aware** chunking: pack whole paragraphs up to a target size, split oversized paragraphs at sentence boundaries, never cross documents, no overlap. Target size is chosen on the tuning set. |
| Location | Every chunk and sentence is a **character span** `[start, end)` into its document's original text. |
| Citation | Claims cite **sentence spans**, e.g. `[mhr-3f2a91c0d4:1840-1932]`. The LLM cites sentence handles; code resolves them to offsets and rejects any citation outside the assembled context. |
| Indexing | Each chunk is indexed with a **contextual header** (`title · source · date`) that is not part of the citable text. |
| Sharing | **One chunk index for every system** (B1–B3, S, S−x, C1). |
| Gold evidence | Mapped onto the same spans, so coverage and gold-overlap metrics are span-overlap checks. |

---

## 1. Documents

### Decision

| Field | MultiHop-RAG | MuSiQue |
|---|---|---|
| `doc_id` | `mhr-` + first 10 hex chars of SHA-256(url) | `msq-` + first 10 hex chars of SHA-256(title) |
| `text` | `body`, verbatim | the title's unique paragraphs joined by a blank line, in order of first appearance in the pinned dev file |
| `title`, `source`, `published_at`, `url` | from the corpus | title only |

Ids are checked for collisions at ingestion. The paragraph order is deterministic but carries no meaning, which is documented.

### Why

- **One title = one document for MuSiQue.** Hard requirement 2 counts *distinct source documents*. The pooled corpus has 21,100 paragraphs but only **17,629 distinct Wikipedia articles**. Some questions' gold paragraphs come from the same article (e.g. two "Josip Broz Tito" paragraphs). If every paragraph were a document, those questions would wrongly count as multi-document. Grouping by title counts sources honestly and matches MultiHop-RAG, where an article is the source.
- **Unmodified text.** Citations are character offsets. Any cleaning (whitespace, quotes, Unicode) before computing offsets would make them point at text that doesn't exist in the source. Normalisation, where needed, happens only inside search and matching, never in the stored text.
- **Hash-based ids.** They're stable across runs and machines, and don't depend on file order, so raw outputs from different runs refer to the same documents.

**Rejected.** *Paragraph = document for MuSiQue:* inflates multi-document counts. *Positional ids (row numbers):* break silently if the file order changes.

---

## 2. Chunking

### Decision

1. Split each document into paragraphs (blank-line breaks in MultiHop-RAG, where all 609 articles have them; original paragraph boundaries in MuSiQue).
2. Pack consecutive paragraphs into a chunk until the **target size** is reached. A chunk never crosses a document boundary.
3. A paragraph larger than the maximum is split at **sentence boundaries**.
4. **No overlap** between chunks.
5. Sizes are counted in tokens with one fixed tokenizer, the same one used for every token budget.
6. The target size is chosen from **{128, 256, 512} tokens** on the tuning set, by the **strongest baseline's (B3) all-evidence coverage** at the fixed evidence budget.

### Why

- **Paragraphs are the text's own boundaries.** Writers put related sentences together. Cutting there keeps facts whole: MultiHop-RAG gold facts are short (median 25 words, max 78) and sit inside paragraphs. A fixed window would regularly cut a gold fact in half, hurting retrieval and making a citation span two chunks.
- **No overlap.** Overlap is the usual fix for windows cutting through content. Paragraph-aware cuts make it mostly unnecessary, and overlap would spend the evidence token budget on duplicated text.
- **Size is tuned, not guessed.** Chunk size strongly affects retrieval, and there's no universally right value. Choosing it on the tuning set follows ADR-0003.
- **Tuned by the baseline, not by our system.** Since every system shares the index (section 5), choosing the size that suits B3 best gives the strongest baseline its best chance. Any gain S shows is then conservative, because the shared substrate wasn't tuned in S's favour.
- **MuSiQue is barely affected.** Its paragraphs are small (median 72 words) and 94% of titles have one paragraph, so most chunks are exactly one paragraph.

**Rejected.**
- *Fixed token windows with overlap:* split facts, and duplicated text wastes the budget.
- *Sentence-level chunks:* lose context ("He said…": who?) and multiply index size.
- *Semantic (embedding-based) chunking:* adds a model dependency and run-to-run variation, with weak evidence of benefit over structure-aware cuts.
- *Whole documents:* median 1,298 words and up to 12,387; too large for the evidence budget.

---

## 3. Locations and citations

### Decision

- Every chunk stores `doc_id`, `start`, `end` (character offsets, end exclusive), its ordinal within the document, and the **sentence spans** inside it.
- Claims cite **sentence spans**: `[doc_id:start-end]`. A claim may cite several spans, including spans from different documents.
- In the prompt, the sentences of the assembled context carry **short handles** (e.g. `S12`). The LLM cites handles; code maps each handle to its exact span.
- A citation is **valid only if its span was in the assembled context** for that question. Anything else is rejected and logged.
- Sentence segmentation is rule-based and deterministic.

### Why

- **Sentence spans rather than chunk spans.** The assignment asks for claim-level citations to *specific source locations*. A 250-token chunk is a location; the one or two sentences that state the fact are a specific one. Smaller spans also make the citation judge (ADR-0003) more accurate, because it checks a claim against the text that supports it, not a block that merely contains it. Sentence spans are free: sentences are segmented during chunking anyway.
- **Handles instead of raw offsets.** LLMs copy long numbers unreliably. Asking for character offsets would produce citations that are off by a few characters or invented. A handle is short, and resolving it is deterministic code.
- **Only in-context spans are valid.** This is a mechanical guarantee for hard requirement 1. A citation must point at text the model was actually shown, so a fabricated or out-of-context citation can't pass silently.
- **Offsets into the original text** make every citation checkable by anyone: slice the document at `start:end`.

**Rejected.** *Chunk-span citations:* simpler, but coarser, and they weaken the judge. *Model-generated offsets or quotes:* unreliable; quotes would need fuzzy matching back to the source.

**Accepted risk.** A rule-based segmenter can mis-split on abbreviations ("U.S.") or quotes. That makes a cited span slightly larger or smaller than one sentence, but never points it at the wrong text, because offsets still come from the original document.

---

## 4. Contextual header

### Decision

Each chunk's **searchable text** is `title · source · date` (MuSiQue: `title`) followed by the chunk text. The same header is shown with the chunk in the LLM's context, and counts toward the evidence budget equally for every system. Offsets and citations cover the chunk text only, never the header.

### Why

- MultiHop-RAG queries constantly name sources and dates ("as reported by TechCrunch on October 6, 2023…"), but a paragraph from the middle of an article rarely mentions its own publication or date. Without the header, neither BM25 nor dense search can use the strongest clue in the query.
- MuSiQue paragraphs often never name their own subject (a "Nanjing" paragraph may just say "the city"), so the title is the missing context.
- The LLM needs the source and date too: temporal questions ask what one source reported before or after another.
- The header is metadata the corpus provides, so it isn't information leaked from the gold labels.

**Rejected.** *Metadata filters only* (e.g. restrict search to source = TechCrunch): this requires parsing the source and date from the query, which is a method decision. Filters may still be added to S later; the header is the shared, simple base.

---

## 5. One shared index

### Decision

Every system (B1–B3, S, S−x, C1) uses the same documents, chunks, headers and index. Systems differ only in how they query it and assemble context.

### Why

- The claim under test is about the **context layer**. If S also had its own chunking, a gain couldn't be attributed to retrieval and assembly rather than to better chunks.
- It is the simplest setup to build and to defend as fair, and it keeps ADR-0003's equal-token-budget comparison meaningful.

---

## 6. Gold evidence on the same spans

### Decision

- **MultiHop-RAG:** each gold `fact` is located in its article's text. All 6,084 facts were verified to appear verbatim up to whitespace, so matching uses whitespace-normalised search with an offset map back to the original text.
- **MuSiQue:** each gold paragraph's span within its title document.
- A gold span counts as **covered** when at least half of its characters fall inside chunks in the assembled context. A gold document counts as covered when at least one of its gold spans is covered.
- Gold-overlap citation precision (ADR-0003) is the share of cited spans that overlap a gold span.

### Why

- Expressing gold and system output in the same coordinates turns coverage and gold-overlap metrics into exact, deterministic span arithmetic.
- **Span-level, not "any chunk from the document".** ADR-0003 defines all-evidence coverage as every gold document reaching the context. Counting a document as present because *some* chunk of it arrived would credit an irrelevant paragraph from a long article. This ADR makes that definition precise: the *gold part* of each document must arrive.
- **The half-overlap rule** handles the rare gold fact that crosses a chunk boundary, without demanding that both halves arrive.

---

## 7. Lost context at chunk boundaries

### Problem

Any chunk boundary, at a paragraph or a forced sentence split, can separate a reference word from what it refers to ("Ronaldo is from Portugal." | "He was ranked the best player…"). Measured on the corpora, **6.1%** of MultiHop-RAG paragraphs (1,740 / 28,711) and **1.6%** of MuSiQue paragraphs (344 / 21,100) start with a reference word (he, she, it, they, this, these…). That's an upper bound: some are self-contained ("This 65-inch Fire TV…").

### Decision

Handle it with what's already decided, plus one small rule. Build nothing extra unless failure analysis shows it's needed.

1. **Whole-paragraph packing** (section 2) keeps most such paragraphs in the same chunk as the paragraph before them. Only those that land first in a chunk are exposed.
2. **The title header** (section 4) supplies the subject. For MuSiQue the title usually *is* the subject; news titles usually name the main subject.
3. **The citation judge sees the cited sentence within its chunk** (amends the judge design in ADR-0003), so "He" can be resolved while support is still judged on the cited sentence. A claim may also cite both sentences.
4. **Neighbour expansion** (also bringing in the preceding sentence or paragraph of a retrieved chunk) is **deferred**. It is added to S only if failure analysis on the tuning set shows lost-reference misses. It's cheap to add later because chunks store their position in the document, and it would then be ablated like any other S component.

### Why

- The affected share is small, and layers 1 and 2 cover most of it at no cost.
- Time goes further on what the assignment grades hardest: finding the *second* document and citation quality. A missed bridge document costs much more than an unresolved pronoun.

**Rejected.** *Overlap between all chunks:* spends budget everywhere to fix a 2–6% case. *Coreference resolution at ingestion:* heavy, error-prone, and rewrites the text, breaking the unmodified-text rule (section 1). *An LLM-written context line per chunk:* effective but costs one LLM call per chunk; listed as a next step.

---

## Consequences

**Positive**
- Every claim's citation can be verified by slicing original text, and out-of-context citations are impossible by construction.
- The multi-document count is honest for both corpora.
- Gains are attributable to the context layer, because chunking is shared and tuned for the baseline.

**Negative**
- Sentence-handle prompting adds tokens to the context (a few per sentence), for every system equally.
- The rule-based sentence splitter will occasionally mis-split.
- A title-grouped MuSiQue document has an arbitrary (though fixed) paragraph order.

## Open questions

- The tokenizer used for all size and budget counts: decided with the models ADR.
- Exact min/max bounds around each target size (e.g. merge paragraphs under 25% of target, split above 150%): fixed during implementation, recorded in config.

## Anticipated challenges

| Challenge | Answer |
|---|---|
| "Why not standard fixed-size chunks?" | They cut short gold facts (median 25 words) in half and need overlap that wastes the budget. Both corpora have real paragraph structure. |
| "How did you pick chunk size?" | On the tuning set, from three candidates, by the strongest *baseline's* coverage, so the shared index favours the baseline, not us. |
| "Is a MuSiQue paragraph a document?" | No: 21,100 paragraphs come from 17,629 articles. Counting paragraphs would inflate the multi-document count. |
| "How do you know a citation is real?" | The model cites handles of sentences it was shown; code resolves them to offsets in the original text and rejects anything outside the context. |
| "Doesn't the header leak answers?" | It's corpus metadata (title, source, date) that every system gets equally, not gold labels. |
| "Why should all systems share one index?" | So a gain can only come from the context layer, which is the claim under test. |
| "Chunks lose context: 'He' without 'Ronaldo'." | Measured: 6.1% / 1.6% of paragraphs start with a reference word. Whole-paragraph packing and the title header cover most cases; the judge sees the cited sentence in its chunk; neighbour expansion is added only if failures show the need. |
| "What does 'covered' mean exactly?" | At least half of a gold span's characters are in the assembled context, not merely some chunk of the right document. |
