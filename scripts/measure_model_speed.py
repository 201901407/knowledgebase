"""Throughput of the embedding model and reranker: random vs length-sorted batches, on Docker
CPU, native CPU and native Apple GPU. Evidence for ADR-0006.

Each model is built from its official config.json with random weights: speed depends on the
architecture, not the weight values, so no weights are downloaded or loaded. Inputs are real
searchable chunks from `go run ./scripts/chunkdump` (256 target used). Needs torch==2.14.1 and
transformers==5.20.2, and tokenizer.json + config.json at <tok_dir>/<org>_<name>/ (revisions
pinned in ADR-0006).

  python -I scripts/measure_model_speed.py <tok_dir> <chunks.jsonl> <out.jsonl> <env-label> <cpu|mps> <threads>

The Docker figures used python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54
with the same two packages, run with --network none and the inputs mounted read-only.
"""
import json, random, sys, time
import torch
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, PreTrainedTokenizerFast

TOK, CHUNKS, OUT, ENV, DEVICE, THREADS = sys.argv[1:7]
torch.manual_seed(0)
torch.set_num_threads(int(THREADS))
BATCH, N_CHUNKS, N_Q, N_CAND, TARGET = 16, 320, 10, 20, 256
dev = torch.device(DEVICE)

def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()

rng = random.Random(7)  # same sampling as bench.py, restricted to target 256
pool, qs = {}, {}
for line in open(CHUNKS):
    r = json.loads(line)
    if r["target"] in (256, 512):
        pool.setdefault((r["bench"], r["target"]), []).append(r["searchable"])
sample = {k: rng.sample(sorted(v), N_CHUNKS) for k, v in sorted(pool.items())}
for line in open(CHUNKS + ".questions"):
    q = json.loads(line)
    qs.setdefault(q["bench"], []).append(q["text"])
qsample = {b: rng.sample(sorted(v), N_Q) for b, v in sorted(qs.items())}

out = open(OUT, "a")
for name, kind in [("BAAI_bge-base-en-v1.5", "embed"), ("BAAI_bge-reranker-base", "rerank")]:
    cfg = AutoConfig.from_pretrained(f"{TOK}/{name}")  # config.json only
    tok = PreTrainedTokenizerFast(tokenizer_file=f"{TOK}/{name}/tokenizer.json")
    tok.pad_token = tok.pad_token or ("[PAD]" if cfg.model_type == "bert" else "<pad>")
    model = (AutoModel if kind == "embed" else AutoModelForSequenceClassification).from_config(cfg).eval().to(dev)
    for bench in ("mhr", "musique"):
        texts = sample[(bench, TARGET)]
        items = texts if kind == "embed" else \
            [(q, texts[(i * N_CAND + j) % N_CHUNKS]) for i, q in enumerate(qsample[bench]) for j in range(N_CAND)]
        def enc(b):
            if kind == "embed":
                return tok(b, padding=True, truncation=True, max_length=512, return_tensors="pt")
            return tok([p[0] for p in b], [p[1] for p in b], padding=True, truncation="only_second",
                       max_length=512, return_tensors="pt")
        for order in ("random", "sorted"):
            its = list(items)
            if order == "sorted":  # by the model's own token length
                lens = [len(enc([x])["input_ids"][0]) for x in its]
                its = [x for _, x in sorted(zip(lens, its), key=lambda t: t[0])]
            batches = [its[i:i + BATCH] for i in range(0, len(its), BATCH)]
            def run(b):
                e = {k: v.to(dev) for k, v in enc(b).items()}
                with torch.inference_mode():
                    model(**e)
                sync()
            run(batches[0]); run(batches[-1])  # warm-up (both shapes), excluded
            t = time.perf_counter()
            for b in batches:
                run(b)
            secs = time.perf_counter() - t
            n = len(its)
            rec = dict(env=ENV, device=DEVICE, model=name, kind=kind, bench=bench, target=TARGET,
                       order=order, items=n, secs=round(secs, 2), per_sec=round(n / secs, 1))
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n"); out.flush()
    del model
