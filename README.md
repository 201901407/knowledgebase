# Knowledge Base as a Context Layer

A knowledge base that works as a context layer for a language model. Given a question, it retrieves evidence from a document collection and assembles a context. The generator then answers from that context alone, and every claim in the answer cites an exact sentence in a source document.

Multi-document questions are hard for standard retrieval: a single query usually serves only one of the question's information needs. This system's **context layer** splits the question into its information needs, retrieves for each need separately, and assembles the context round-robin, so every need gets a share of the evidence budget.

## Results

On 300 evaluation questions from the open [MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) benchmark, against a strong hybrid retrieval baseline (BM25 + dense, reciprocal rank fusion, cross-encoder reranking), with the same generator, prompt and evidence budget:

- **All-evidence coverage of 55.1%, against 40.4%** on answerable questions (+14.7 points, 95% CI +9.4 to +20.0)
- **Answer accuracy of 75.0%, against 68.0%** (+7.0 points, 95% CI +2.3 to +12.0; McNemar p = 0.0075)
- **Answerable questions wrongly declined: 9.4%, against 20.4%.** S still correctly declines 34 of the 35 null questions.
- **Every shown sentence cites an exact source sentence**, with citation recall and precision on par with the baseline

![Answer accuracy from simple floors to the oracle ceiling: S 75.0%, baseline 68.0%, closed-book model 56.3%, majority answer per type 54.7%.](docs/img/accuracy-ladder.svg)

The full evaluation is in **[EVAL.md](EVAL.md)**. The architecture and the reasons behind it are in **[DESIGN.md](DESIGN.md)**.

## Reproduce the results

Every number is rebuilt from the raw outputs committed in this repository: retrieval lists with all scores, assembled contexts, generator replies and judge verdicts. No API keys, models or search engine are needed.

Requirements: Go 1.27+, Python 3 (standard library only), and `curl`, `unzip` and `shasum` (standard on macOS and most Linux systems).

```bash
make datasets   # download the public datasets and verify their checksums
make eval       # rebuild results/mhr.md from the committed raw outputs
make audit      # re-check every reported number with independent code
```

`results/mhr.md` comes out byte for byte identical to the committed copy (`git diff` shows nothing), and the audit ends with `problems: 0`.

The committed raw outputs record exactly what every model returned, which is why every number reproduces exactly. For new runs, `bin/kb eval` and `bin/kb judge` regenerate any run from the configuration in its `runs/.../config.json` (API keys required).

## Ask a question

Requirements: Docker, Python 3.11, about 6 GB of disk for models and data, and a [Groq](https://console.groq.com) API key in a `.env` file as `GROQ_API_KEY=...`. The Apple GPU is used when present; otherwise the CPU.

```bash
make setup      # start OpenSearch, install the model driver, fetch and verify models and datasets
make ingest     # chunk, embed and index the MultiHop-RAG corpus
bin/kb ask "Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"
```

`kb ask` runs the context layer with exactly the evaluated settings. It prints the queries, the answer, and each sentence's sources: the document, the exact character span and the cited sentence. After the models load, a question takes about five seconds.

```text
Answer: Sam Bankman‑Fried

  The Verge reports that Sam Bankman‑Fried, founder of FTX, is on trial for wire fraud and conspiracy. [1, 2, …]
  TechCrunch also reports that Sam Bankman‑Fried is facing a criminal trial for fraud and conspiracy. [6, 7]

Sources:
  [1] The FTX trial is bigger than Sam Bankman-Fried · The Verge · 2023-09-28
      mhr-65f314cd10, characters 520-684
      "Bankman-Fried, the founder of FTX and Alameda Research, is facing seven counts of criminal charges: …"
  …
```


## Runtime and cost

Times measured on a fresh clone on an Apple-silicon laptop. Token counts come from the committed raw outputs.

| Step | Time | Cost |
|---|---|---|
| `make datasets` | about 30 s | free |
| `make eval`, `make audit` | under 1 min | free, no API keys or models |
| `make setup` | about 6 min (3.8 GB of model weights) | free |
| `make ingest` | about 7 min on the Apple GPU, for the three chunk-size indexes; longer on CPU | free |
| `kb ask` | about 10 s to load the models, then about 5 s per question | about 2,900 input and 250 output tokens per question, a small fraction of a cent |
| Regenerating every evaluation answer (`kb eval`) | about 5 s per question for S's retrieval, about 0.5 s per generator call | 1,765 generator calls, 2.7M input and 0.23M output tokens: under $1 at Groq's `gpt-oss-20b` prices |
| Re-judging the evaluation split (`kb judge`) | about 2.5 s per call | 568 judge calls, 0.75M input and 0.53M output tokens with thinking on: about $3 at $0.80 / $4.00 per 1M tokens, retries included |

## Repository layout

| Path | Contents |
|---|---|
| [`cmd/kb/`](cmd/kb) | The `kb` CLI: `ingest`, `ask`, `eval`, `judge`, `report`, `split`, `score` |
| [`internal/`](internal) | Documents and chunking (`corpus`, `textproc`), indexing and retrieval (`kbindex`, `search`), the context layer and baselines (`systems`), generation and provenance (`answer`), LLM client (`llm`), metrics and statistics (`metrics`), citation judge (`judge`) |
| [`driver/`](driver) | The embedder and reranker driver: a logic-free Python process with pinned dependencies |
| [`data/splits/`](data/splits) | The committed tuning and evaluation question lists |
| [`runs/`](runs) | Every raw output behind the results, one directory per run, keyed by its configuration |
| [`results/`](results) | The generated results ([`mhr.md`](results/mhr.md)) and the runs behind them ([`mhr_runs.json`](results/mhr_runs.json)) |
| [`scripts/`](scripts) | Dataset and model fetchers with checksums, the independent audit, and the chart generator |
| [`docs/adr/`](docs/adr/README.md) | Architecture decision records: every design and evaluation decision, with alternatives and evidence |

## Data and models

- **Benchmark:** MultiHop-RAG (ODC-BY) at a pinned revision. MuSiQue (CC BY 4.0) is set up as a second benchmark. Downloads are checksum-verified ([ADR-0001](docs/adr/0001-benchmark-selection.md)).
- **Retrieval models:** `BAAI/bge-base-en-v1.5` (embedder) and `BAAI/bge-reranker-large` (cross-encoder), at pinned revisions, safetensors only ([ADR-0006](docs/adr/0006-retrieval-models-and-runtime.md)).
- **LLMs:** `openai/gpt-oss-20b` splits questions and generates answers. `qwen/qwen3.8-27b` judges citations. Both are served by Groq through the OpenAI-compatible API ([ADR-0005](docs/adr/0005-models-and-budget.md)).
