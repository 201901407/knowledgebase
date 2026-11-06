"""Read-only: share of searchable chunks (header + chunk text, ADR-0002 section 4) that exceed the
embedding model's and reranker's 512-token input limit, per chunk target. Evidence for ADR-0006.

Uses tokenizer files only (no model weights): tokenizer.json from the official BAAI repositories at
the revisions pinned in ADR-0006, placed at <tok_dir>/<org>_<name>/tokenizer.json.
Requires tokenizers==0.22.1. Usage:
  go run ./scripts/chunkdump -targets 128,256,320,384,448,512 -out <dir>/chunks.jsonl
  python3 -I scripts/measure_model_inputs.py <dir>/chunks.jsonl <tok_dir>
"""
import json, sys, statistics
from collections import defaultdict
from tokenizers import Tokenizer

chunks_path, tok_dir = sys.argv[1], sys.argv[2]
LIMIT = 512  # BERT: 512 positions; XLM-R: 514 positions minus 2 padding offsets = 512

def load(name):
    t = Tokenizer.from_file(f"{tok_dir}/{name}/tokenizer.json")
    t.no_truncation()
    t.no_padding()
    return t

emb = load("BAAI_bge-base-en-v1.5")
rer = load("BAAI_bge-reranker-base")

# Special-token overheads, measured rather than assumed.
emb_over = len(emb.encode("a").ids) - len(emb.encode("a", add_special_tokens=False).ids)
pair_over = len(rer.encode("a", "b").ids) - 2 * len(rer.encode("a", add_special_tokens=False).ids)
print(f"special tokens: embedder single={emb_over}, reranker pair={pair_over}")

qlen = defaultdict(list)
for line in open(chunks_path + ".questions"):
    q = json.loads(line)
    qlen[q["bench"]].append(len(rer.encode(q["text"], add_special_tokens=False).ids))
qp = {}
for b, xs in sorted(qlen.items()):
    xs.sort()
    qp[b] = (xs[len(xs) // 2], xs[int(len(xs) * 0.95)], xs[-1])
    print(f"{b:8s} questions n={len(xs)} reranker tokens p50={qp[b][0]} p95={qp[b][1]} max={qp[b][2]}")

rows = defaultdict(list)
for line in open(chunks_path):
    r = json.loads(line)
    rows[(r["bench"], r["target"])].append(r)

print(f"\n{'bench':8s} {'target':>6s} {'chunks':>6s} {'over tgt':>8s} | {'embed>512':>9s} {'lost':>5s} | "
      f"{'rerank>512 q p50':>16s} {'q p95':>7s} {'q max':>7s} {'lost@p95':>8s}")
for (bench, target), rs in sorted(rows.items()):
    ts = [r["searchable"] for r in rs]
    e = [len(x.ids) for x in emb.encode_batch(ts)]
    p = [len(x.ids) for x in rer.encode_batch(ts, add_special_tokens=False)]
    over_target = sum(r["o200k_chunk"] > target for r in rs)
    et = [n - LIMIT for n in e if n > LIMIT]
    q50, q95, qmax = qp[bench]
    share = lambda q: 100 * sum(n + q + pair_over > LIMIT for n in p) / len(rs)
    lost95 = [n + q95 + pair_over - LIMIT for n in p if n + q95 + pair_over > LIMIT]
    print(f"{bench:8s} {target:6d} {len(rs):6d} {over_target:8d} | "
          f"{100 * len(et) / len(rs):8.2f}% {statistics.mean(et) if et else 0:5.0f} | "
          f"{share(q50):15.2f}% {share(q95):6.2f}% {share(qmax):6.2f}% {statistics.mean(lost95) if lost95 else 0:8.0f}")
