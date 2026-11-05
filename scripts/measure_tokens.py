"""Read-only: exact token counts (tiktoken o200k_base) under ADR-0002 paragraph-aware packing.

Evidence for ADR-0005. Requires tiktoken==0.14.0. Usage:
  python3 -I scripts/measure_tokens.py data/raw/multihop_rag/MultiHopRAG.json \
      data/raw/multihop_rag/corpus.json data/raw/musique/data/musique_ans_v1.0_dev.jsonl
"""
import json, re, sys, statistics as st
import tiktoken

ENC = tiktoken.get_encoding("o200k_base")
CL = tiktoken.get_encoding("cl100k_base")
def T(s): return len(ENC.encode(s, disallowed_special=()))

def summ(name, xs):
    xs = sorted(xs); n = len(xs); q = lambda p: xs[min(n - 1, int(p * n))]
    print(f"  {name:<46} n={n:<6} p50={q(.5):>6.0f} p90={q(.9):>6.0f} p99={q(.99):>6.0f} max={xs[-1]:>6.0f} mean={st.mean(xs):>7.1f}")
    return st.mean(xs)

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

def paragraphs(text, sep):
    """Yield (start, end) char spans of non-empty paragraphs."""
    pos = 0
    for part in text.split(sep):
        s = pos; pos += len(part) + len(sep)
        if part.strip(): yield (s, s + len(part))

def pieces(text, a, b, target):
    """Split one paragraph span into spans of <= target tokens at sentence boundaries."""
    if T(text[a:b]) <= target: return [(a, b)]
    out, cur_s, cur_e = [], None, None
    starts = [a] + [a + m.end() for m in SENT.finditer(text[a:b])]
    sents = [(s, (starts[i + 1] if i + 1 < len(starts) else b)) for i, s in enumerate(starts)]
    for s, e in sents:
        if cur_s is None: cur_s, cur_e = s, e
        elif T(text[cur_s:e]) <= target: cur_e = e
        else: out.append((cur_s, cur_e)); cur_s, cur_e = s, e
    out.append((cur_s, cur_e))
    return out  # a single sentence over target stays whole (rare; reported)

def chunk(text, sep, target):
    units = [p for a, b in paragraphs(text, sep) for p in pieces(text, a, b, target)]
    chunks, cur = [], None
    for a, b in units:
        if cur is None: cur = [a, b]
        elif T(text[cur[0]:b]) <= target: cur[1] = b
        else: chunks.append(tuple(cur)); cur = [a, b]
    if cur: chunks.append(tuple(cur))
    return chunks

def norm_find(body, fact):
    out, idx, prev = [], [], False
    for i, ch in enumerate(body):
        if ch.isspace():
            if prev: continue
            out.append(" "); idx.append(i); prev = True
        else: out.append(ch); idx.append(i); prev = False
    s = "".join(out); f = " ".join(fact.split()); p = s.find(f)
    return None if p < 0 else (idx[p], idx[p + len(f) - 1] + 1)

mhr_q, mhr_c, msq = sys.argv[1:4]
SIZES = (128, 256, 512)

# ---------------- MultiHop-RAG ----------------
print("== MultiHop-RAG (o200k_base)")
Q = json.load(open(mhr_q)); C = json.load(open(mhr_c))
docs = {d["url"]: d for d in C}
hdr = {u: T(f'{d["title"]} · {d["source"]} · {d["published_at"][:10]}\n') for u, d in docs.items()}
corpus_tok = sum(T(d["body"]) for d in C)
print(f"  corpus tokens o200k={corpus_tok:,}  cl100k={sum(len(CL.encode(d['body'], disallowed_special=())) for d in C):,}")
summ("article tokens", [T(d["body"]) for d in C])
summ("header tokens per chunk", list(hdr.values()))
summ("query tokens", [T(q["query"]) for q in Q])
summ("answer tokens", [T(q["answer"]) for q in Q])
nn = [q for q in Q if q["evidence_list"]]
summ("gold facts per non-null query", [len(q["evidence_list"]) for q in nn])
summ("gold fact tokens per query (raw facts)", [sum(T(e["fact"]) for e in q["evidence_list"]) for q in nn])
spans = {}
for q in nn:
    for e in q["evidence_list"]:
        k = (e["url"], e["fact"])
        if k not in spans: spans[k] = norm_find(docs[e["url"]]["body"], e["fact"])
print("  facts not located:", sum(v is None for v in spans.values()))
MHR = {}
for size in SIZES:
    ch = {u: chunk(d["body"], "\n\n", size) for u, d in docs.items()}
    ntok = {u: [T(d["body"][a:b]) for a, b in ch[u]] for u, d in docs.items()}
    allc = [t for u in ntok for t in ntok[u]]
    over = sum(t > size for t in allc)
    print(f" -- target {size}: chunks={len(allc):,}  over-target(single long sentence)={over}")
    summ(f"chunk tokens @{size}", allc)
    need, ngold = [], []
    for q in nn:
        g = set()
        for e in q["evidence_list"]:
            a, b = spans[(e["url"], e["fact"])]
            for i, (ca, cb) in enumerate(ch[e["url"]]):
                if ca < b and a < cb: g.add((e["url"], i))
        ngold.append(len(g)); need.append(sum(ntok[u][i] + hdr[u] for u, i in g))
    summ(f"gold chunks per query @{size}", ngold)
    MHR[size] = summ(f"tokens for all gold chunks+headers @{size}", need)
    MHR[(size, "chunk")] = st.mean(allc) + st.mean(hdr.values())

# ---------------- MuSiQue ----------------
print("== MuSiQue-Ans dev (o200k_base)")
rows = [json.loads(l) for l in open(msq)]
pool, order = {}, []
for r in rows:
    for p in r["paragraphs"]:
        t = p["title"]
        if t not in pool: pool[t] = []; order.append(t)
        if p["paragraph_text"] not in pool[t]: pool[t].append(p["paragraph_text"])
mdocs = {t: "\n\n".join(pool[t]) for t in order}
mhdr = {t: T(t + "\n") for t in order}
print(f"  pooled docs={len(mdocs):,} paragraphs={sum(len(v) for v in pool.values()):,} corpus tokens={sum(T(x) for x in mdocs.values()):,}")
ev = [r for r in rows if len({p["title"] for p in r["paragraphs"] if p["is_supporting"]}) >= 2]
summ("question tokens", [T(r["question"]) for r in ev])
summ("answer tokens", [T(r["answer"]) for r in ev])
summ("gold paragraphs per question", [sum(p["is_supporting"] for p in r["paragraphs"]) for r in ev])
summ("gold paragraph tokens per question (raw)", [sum(T(p["paragraph_text"]) for p in r["paragraphs"] if p["is_supporting"]) for r in ev])
MSQ = {}
for size in SIZES:
    ch = {t: chunk(mdocs[t], "\n\n", size) for t in order}
    ntok = {t: [T(mdocs[t][a:b]) for a, b in ch[t]] for t in order}
    allc = [x for t in ntok for x in ntok[t]]
    print(f" -- target {size}: chunks={len(allc):,}")
    summ(f"chunk tokens @{size}", allc)
    need, ngold = [], []
    for r in ev:
        g = set()
        for p in r["paragraphs"]:
            if not p["is_supporting"]: continue
            t = p["title"]; a = mdocs[t].find(p["paragraph_text"]); b = a + len(p["paragraph_text"])
            for i, (ca, cb) in enumerate(ch[t]):
                if ca < b and a < cb: g.add((t, i))
        ngold.append(len(g)); need.append(sum(ntok[t][i] + mhdr[t] for t, i in g))
    summ(f"gold chunks per question @{size}", ngold)
    MSQ[size] = summ(f"tokens for all gold chunks+headers @{size}", need)
    MSQ[(size, "chunk")] = st.mean(allc) + st.mean(mhdr.values())

json.dump({"mhr": {str(k): v for k, v in MHR.items()}, "msq": {str(k): v for k, v in MSQ.items()},
           "mhr_q": st.mean(T(q["query"]) for q in Q), "msq_q": st.mean(T(r["question"]) for r in ev)},
          open(sys.argv[4] if len(sys.argv) > 4 else "/dev/null", "w"), indent=1)
