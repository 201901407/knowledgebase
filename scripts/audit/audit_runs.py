"""Independent audit of the reported runs (ADR-0004 section 8). Python standard library only;
shares no code with kb. Run `make eval` first: it writes the scores.jsonl files compared here.

From the raw MultiHop-RAG files and each run's raw records, for the runs a run list names:
  context runs
    - gold facts located in their articles (whitespace-normalised search)
    - all-evidence coverage recomputed from the context's sentence spans (half-overlap rule,
      ADR-0002 section 6) and compared with kb's per-question scores
    - each record's internal consistency: fused scores and order, reranked top, ranked order,
      S's round-robin assembly, every ablation against base S, the context a subsequence of
      the ranked list, the evidence budget kept
  answer runs
    - each context equal to the retrieve record it answers; config differences as expected
    - every C1 context covers every gold fact
    - the reply parsed by an independent parser; the output gate re-derived from the raw
      explanation (an answer survives if any handle it cites is in its context); accuracy on
      the shown and the generated answer, abstentions, McNemar's exact test
  judge runs (ADR-0003 section 3.4)
    - config: the listed answers, split, system and pass
    - every answer in the judge's scope (the first judge_questions ids of the split list) whose
      re-derived shown answer isn't the abstention is judged, once; nothing shown as the
      abstention is judged
    - every judged claim is text of the raw explanation, and its handles are cited there and
      are in the context
    - citation recall and precision recounted within scope; each repeat pair's settings differ
      only in the prompt version, and their agreement is recounted
  floors and B0 (ADR-0003 sections 2.1-2.2)
    - F1 (most common answer per type outside the split) and F2 ("Yes") recomputed; B0 graded
      on its answer as given, without the output gate
  results/<benchmark>.md
    - its coverage, accuracy, McNemar, judge, floor and B0 numbers equal the independent ones
Usage: audit_runs.py results/<benchmark>_runs.json [data/raw]
"""
import hashlib, json, math, os, re, sys, unicodedata

runs_path = sys.argv[1]
raw = sys.argv[2] if len(sys.argv) > 2 else "data/raw"
RL = json.load(open(runs_path))
assert RL["benchmark"] == "mhr", "only MultiHop-RAG is audited here"
arts = json.load(open(os.path.join(raw, "multihop_rag", "corpus.json")))
doc_id = lambda url: "mhr-" + hashlib.sha256(url.encode()).hexdigest()[:10]
body = {doc_id(a["url"]): a["body"] for a in arts}
QS = {"mhr-q-" + hashlib.sha256(q["query"].encode()).hexdigest()[:10]: q for q in json.load(open(os.path.join(raw, "multihop_rag", "MultiHopRAG.json")))}

problems = 0
def bad(msg):
    global problems
    problems += 1
    if problems <= 30:
        print("  PROBLEM:", msg)

def find(text, fact):
    m = re.search(r"\s+".join(re.escape(w) for w in fact.split()), text)
    return (m.start(), m.end()) if m else None

GOLD = {}
for qid, q in QS.items():
    spans = []
    for e in q["evidence_list"]:
        d = doc_id(e["url"]); s = find(body[d], e["fact"])
        if not s:
            bad(f"{qid}: gold fact not found in {d}")
            continue
        spans.append((d, *s))
    GOLD[qid] = spans

def covered(span, handles):
    """At least half of the gold span lies inside the union of the context's sentence spans,
    sentences of one document merged across whitespace-only gaps (they are one text run)."""
    d, s, e = span
    ss = sorted((h["start"], h["end"]) for h in handles if h["doc_id"] == d)
    merged = []
    for a, b in ss:
        if merged and body[d][merged[-1][1]:a].strip() == "":
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    inside = sum(max(0, min(e, b) - max(s, a)) for a, b in merged)
    return 2 * inside >= e - s

def all_evidence(qid, handles):
    by_doc = {}
    for sp in GOLD[qid]:
        by_doc[sp[0]] = by_doc.get(sp[0], False) or covered(sp, handles)
    return all(by_doc.values())

load = lambda d, f: {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(d, f + ".jsonl")) if l.strip()}
cfg_of = lambda d: json.load(open(os.path.join(d, "config.json")))
kb_scores = lambda d: {json.loads(l)["key"].split("/", 1)[1]: json.loads(l) for l in open(os.path.join(d, "scores.jsonl"))}

def check_record(qid, r, cfg, base):
    """Internal consistency of one retrieve record (ADR-0007 sections 2-4, ADR-0008)."""
    sysname, ctx, ranked = cfg["system"], r["context"], r["ranked"]
    if ctx["evidence_tokens"] > cfg["evidence_budget_tokens"]: bad(f"{qid}: evidence over budget")
    it = iter(ranked)
    if not all(c in it for c in ctx["chunks"]): bad(f"{qid}: context not a subsequence of the ranked list")
    def fused_ok(cs, depth):
        for c in cs:
            want = sum(1 / (60 + c[k]) for k in ("bm25_rank", "dense_rank") if c.get(k))
            if abs(want - c["rrf"]) > 1e-12: bad(f"{qid}: fused score mismatch")
        if [c["chunk"] for c in sorted(cs, key=lambda c: (-c["rrf"], c["chunk"]))] != [c["chunk"] for c in cs]: bad(f"{qid}: fused order")
        if any("rerank" not in c for c in cs[:depth]) or any("rerank" in c for c in cs[depth:]): bad(f"{qid}: not the fused top {depth} reranked")
        return [c["chunk"] for c in sorted(cs[:depth], key=lambda c: (-c["rerank"], c["chunk"]))]
    if sysname in ("B1", "B2"):
        k = "bm25_rank" if sysname == "B1" else "dense_rank"
        cs = r["candidates"]
        if any(k not in c for c in cs) or [c["chunk"] for c in sorted(cs, key=lambda c: c[k])] != ranked: bad(f"{qid}: {sysname} ranked list not in {k} order")
        return
    if sysname == "B3":
        if fused_ok(r["candidates"], cfg["rerank_depth"]) != ranked: bad(f"{qid}: ranked list not by reranker score")
        return
    abl = sysname[2:]
    if abl:
        if base is None: bad(f"{qid}: no base S record"); return
        if abl in ("original-question", "anchor-check", "round-robin"):
            drop = {"original-question": "original", "anchor-check": "rule"}.get(abl)
            want = [x for x in base["queries"] if x["kind"] != drop] if len(base["queries"]) > 1 else base["queries"]
            if r["queries"] != want: bad(f"{qid}: ablation searches differ from base S minus {drop}")
        if abl == "per-need-scoring":
            strip = lambda qs: [(x["text"], x["kind"], [(c["chunk"], c.get("bm25_rank"), c.get("dense_rank")) for c in x["candidates"]]) for x in qs]
            if strip(r["queries"]) != strip(base["queries"]): bad(f"{qid}: first stage differs from base S")
    lists = []
    for x in r["queries"]:
        if fused_ok(x["candidates"], cfg["rerank_depth"]) != x["ranked"]: bad(f"{qid}: per-query ranked order")
        lists.append(x["ranked"])
    if abl == "round-robin":
        best = {}
        for x in r["queries"]:
            for c in x["candidates"]:
                if "rerank" in c and (c["chunk"] not in best or c["rerank"] > best[c["chunk"]]): best[c["chunk"]] = c["rerank"]
        want = sorted(best, key=lambda k: (-best[k], k))
    else:
        want, seen, i = [], set(), 0
        while any(i < len(l) for l in lists):
            for l in lists:
                if i < len(l) and l[i] not in seen: seen.add(l[i]); want.append(l[i])
            i += 1
    if want != ranked: bad(f"{qid}: assembly order")

# --- context runs
coverage = {}
def audit_context(sysname, d, base_dir):
    cfg, recs, kb = cfg_of(d), load(d, "retrieve"), kb_scores(d)
    if cfg["system"] != sysname or cfg["split"] != RL["split"]: bad(f"{d}: config says {cfg['system']} {cfg['split']}")
    base = load(base_dir, "retrieve") if base_dir else {}
    per_q = {}
    for qid, r in recs.items():
        check_record(qid, r, cfg, base.get(qid))
        if GOLD[qid]:
            per_q[qid] = all_evidence(qid, r["context"]["handles"])
            if per_q[qid] != bool(kb[qid]["all_evidence"]): bad(f"{d} {qid}: coverage differs from kb")
    coverage[d] = per_q
    print(f"context {sysname:20s} {os.path.basename(d)}: {len(recs)} records; all-evidence {sum(per_q.values())}/{len(per_q)} = {100*sum(per_q.values())/len(per_q):.1f}%")

for sysname, d in sorted(RL["context"].items()):
    audit_context(sysname, d, RL["context"]["S"] if sysname.startswith("S-") else None)
for sysname, d in sorted(RL["history"]["context"].items()):
    audit_context(sysname, d, None)

# --- answer runs
norm = lambda s: " ".join("".join(c for c in s.lower() if unicodedata.category(c)[0] not in "PS").split())
ABST = "insufficient information"
def parse(rawreply):
    m = re.search(r"ANSWER\W*(.*?)\W*EXPLANATION\W*(.*)", rawreply, re.S | re.I)
    if not (m and rawreply.lstrip(" *\n").upper().startswith("ANSWER")):
        return None, ""
    return norm(m.group(1).strip(" *\n")), m.group(2)

answers = {}
def audit_answers(sysname, d, retrieve_dir, prompt):
    cfg, recs, kb = cfg_of(d), load(d, "generate"), kb_scores(d)
    if cfg["system"] != sysname or cfg["split"] != RL["split"] or cfg["prompt_version"] != prompt: bad(f"{d}: config")
    if retrieve_dir:
        if cfg.get("retrieve") != os.path.basename(retrieve_dir): bad(f"{d}: answers {cfg.get('retrieve')}, not {retrieve_dir}")
        R = load(retrieve_dir, "retrieve")
        for qid, g in recs.items():
            if g["context"] != R[qid]["context"]: bad(f"{d} {qid}: context differs from its retrieve record")
    per_q = {}
    for qid, g in recs.items():
        q = QS[qid]; gold = norm(q["answer"])
        a, expl = parse(g["raw"])
        handles = {h["h"] for h in g["context"]["handles"] or []}
        cited = {h.strip() for grp in re.findall(r"\[(S\d+(?:\s*,\s*S\d+)*)\]", expl) for h in grp.split(",")}
        if prompt == "answer-closed-v1":  # B0: no sources, so no gate (ADR-0003 section 2.1)
            shown = a if a is not None else ABST
        else:
            shown = a if a is not None and (a == ABST or cited & handles) else ABST
        per_q[qid] = dict(correct=shown == gold, generated=a == gold, abstained=shown == ABST, null=q["question_type"] == "null_query")
        if sysname == "C1" and not all(covered(sp, g["context"]["handles"]) for sp in GOLD[qid]): bad(f"{d} {qid}: C1 context misses a gold fact")
        k = kb[qid]
        if (per_q[qid]["correct"], per_q[qid]["generated"], per_q[qid]["abstained"]) != (bool(k["correct"]), bool(k["correct_generated"]), bool(k["abstained"])):
            bad(f"{d} {qid}: answer scores differ from kb")
    answers[d] = per_q
    n = len(per_q); acc = sum(v["correct"] for v in per_q.values()); gen = sum(v["generated"] for v in per_q.values())
    print(f"answers {sysname:20s} {os.path.basename(d)}: {n} replies; accuracy {acc}/{n} = {100*acc/n:.1f}%, before the gate {gen}/{n} = {100*gen/n:.1f}%")

for sysname, d in sorted(RL["answers"].items()):
    audit_answers(sysname, d, RL["context"].get(sysname), "answer-closed-v1" if sysname == "B0" else "answer-v2")
for sysname, d in sorted(RL["history"]["answers"].items()):
    audit_answers(sysname, d, RL["history"]["context"].get(sysname), "answer-v1")

S, B = answers[RL["answers"]["S"]], answers[RL["answers"]["B3"]]
only_s = sum(1 for k in S if S[k]["correct"] and not B[k]["correct"])
only_b = sum(1 for k in S if B[k]["correct"] and not S[k]["correct"])
n = only_s + only_b
p_mcnemar = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_s, only_b) + 1)) / 2 ** n)
print(f"McNemar S vs B3: {only_s} vs {only_b}, p = {p_mcnemar:.4f}")

# --- judge runs
squash = lambda t: re.sub(r"\s+", "", t)
HG = r"\[(S\d+(?:\s*,\s*S\d+)*)\]"
K = RL.get("judge_questions", 0)
order = [l.strip() for l in open(os.path.join(os.path.dirname(raw.rstrip("/")) or ".", "splits", "mhr_" + RL["split"] + ".txt")) if l.strip()]
scope = set(order[:K]) if K else set(order)
def judge_lines(d, gdir, shown):
    lines = [json.loads(l) for l in open(os.path.join(d, "judge.jsonl")) if l.strip()]
    J = {r["qid"]: r for r in lines}
    if len(J) != len(lines): bad(f"{d}: a question judged twice")
    if not set(J) <= shown: bad(f"{d}: judged an answer shown as the abstention")
    G = load(gdir, "generate")
    for qid, r in J.items():
        _, expl = parse(G[qid]["raw"])
        bare = squash(re.sub(HG, "", expl))
        handles = {h["h"] for h in G[qid]["context"]["handles"]}
        cited = {h.strip() for grp in re.findall(HG, expl) for h in grp.split(",")}
        if not r["claims"]: bad(f"{d} {qid}: no claims")
        for c in r["claims"]:
            if squash(c["text"]) not in bare: bad(f"{d} {qid} {c['id']}: claim isn't explanation text")
            if not c["handles"] or not set(c["handles"]) <= handles & cited or len(c["relevant"]) != len(c["handles"]): bad(f"{d} {qid} {c['id']}: handles")
    return J
def shown_of(gdir, split_order=None):
    G = load(gdir, "generate")
    out = set()
    for qid, g in G.items():
        a, expl = parse(g["raw"])
        handles = {h["h"] for h in g["context"]["handles"] or []}
        cited = {h.strip() for grp in re.findall(HG, expl) for h in grp.split(",")}
        if a is not None and a != ABST and cited & handles: out.add(qid)
    return out
def audit_judge(sysname, d):
    cfg, gdir = cfg_of(d), RL["answers"][sysname]
    if (cfg["system"], cfg["split"], cfg["answers"], cfg["pass"]) != (sysname, RL["split"], os.path.basename(gdir), 1): bad(f"{d}: config")
    shown = shown_of(gdir)
    J = judge_lines(d, gdir, shown)
    if not (shown & scope) <= set(J): bad(f"{d}: {len((shown & scope) - set(J))} answers in scope not judged")
    claims = [c for q, r in J.items() if q in scope for c in r["claims"]]
    sup = sum(c["supported"] for c in claims); cits = sum(len(c["relevant"]) for c in claims); rel = sum(sum(c["relevant"]) for c in claims)
    n = len(set(J) & scope)
    print(f"judge {sysname:20s} {os.path.basename(d)}: {n} answers in scope; recall {sup}/{len(claims)} = {100*sup/len(claims):.1f}%, precision {rel}/{cits} = {100*rel/cits:.1f}%")
    return (n, len(claims), sup, cits, rel)

judged = {sysname: audit_judge(sysname, d) for sysname, d in sorted(RL.get("judge", {}).items())}
agree = [0, 0, 0, 0, 0]
for pr in RL.get("judge_repeats", []):
    ca, cb = cfg_of(pr["a"]), cfg_of(pr["b"])
    strip = lambda c: {k: v for k, v in c.items() if k not in ("prompt_version", "prompt_sha")}
    if strip(ca) != strip(cb) or ca["prompt_version"] == cb["prompt_version"]: bad(f"judge repeat {pr}: settings differ beyond the prompt version")
    gdir = os.path.join(os.path.dirname(pr["a"]), ca["answers"])
    shown = shown_of(gdir)
    A, B = judge_lines(pr["a"], gdir, shown), judge_lines(pr["b"], gdir, shown)
    for q in set(A) & set(B):
        agree[0] += 1
        for a, b in zip(A[q]["claims"], B[q]["claims"]):
            if a["text"] != b["text"] or a["handles"] != b["handles"]: bad(f"judge repeat {q}: claims differ")
            agree[1] += 1; agree[2] += a["supported"] == b["supported"]
            for x, y in zip(a["relevant"], b["relevant"]): agree[3] += 1; agree[4] += x == y
if RL.get("judge_repeats"):
    print(f"judge repeat: {agree[0]} answers; {agree[2]}/{agree[1]} claim verdicts agree, {agree[4]}/{agree[3]} citation verdicts")

# --- the published results file
report = open(os.path.join(os.path.dirname(runs_path), RL["benchmark"] + ".md")).read()
def row(section, system):
    part = report.split(section, 1)[1]
    m = re.search(r"^\| " + re.escape(system) + r" \| (\d+) \| ([0-9.]+)% \| ([0-9.]+)% \|", part, re.M)
    return (int(m.group(1)), float(m.group(2)), float(m.group(3))) if m else None
for sysname, d in RL["context"].items():
    v = coverage[d]; r = row("## 1. Context", sysname)
    if r is None or r[0] != len(v) or abs(r[1] - round(100 * sum(v.values()) / len(v), 1)) > 1e-9: bad(f"results: {sysname} coverage row {r}")
for sysname, d in RL["answers"].items():
    if sysname == "B0": continue  # a reference row, checked below
    v = answers[d]; r = row("## 2. Answers", sysname); nn = len(v)
    want = (nn, round(100 * sum(x["correct"] for x in v.values()) / nn, 1), round(100 * sum(x["generated"] for x in v.values()) / nn, 1))
    if r is None or r[0] != want[0] or abs(r[1] - want[1]) > 1e-9 or abs(r[2] - want[2]) > 1e-9: bad(f"results: {sysname} answers row {r}, independent {want}")
m = re.search(r"S right and B3 wrong on (\d+) questions, the reverse on (\d+); p = ([0-9]+\.[0-9]+)", report)
if not m or (int(m.group(1)), int(m.group(2))) != (only_s, only_b) or abs(float(m.group(3)) - round(p_mcnemar, 4)) > 1e-9: bad("results: McNemar line")
pc = lambda x, n: round(100 * x / n, 1)
for sysname, (n, c, sup, cits, rel) in judged.items():
    m = re.search(r"^\| " + re.escape(sysname) + r" \| (\d+) \| (\d+) \| ([0-9.]+)% \| (\d+) \| ([0-9.]+)% \|$", report.split("## 5.", 1)[-1], re.M)
    if not m or (int(m.group(1)), int(m.group(2)), int(m.group(4))) != (n, c, cits) or abs(float(m.group(3)) - pc(sup, c)) > 1e-9 or abs(float(m.group(5)) - pc(rel, cits)) > 1e-9:
        bad(f"results: {sysname} judge row")
if RL.get("judge_repeats"):
    m = re.search(r"same (\d+) answers, which differ only in the JSON mode\): (\d+) / (\d+) claim verdicts agree \([0-9.]+%\), (\d+) / (\d+) citation verdicts", report)
    if not m or [int(m.group(1)), int(m.group(3)), int(m.group(2)), int(m.group(5)), int(m.group(4))] != agree: bad("results: judge agreement line")
if K:
    m = re.search(r"Scope: the first (\d+) of the (\d+) questions", report)
    if not m or (int(m.group(1)), int(m.group(2))) != (K, len(order)): bad("results: judge scope line")
# floors and B0: the "all questions" reference row
split_ids = [l.strip() for l in open(os.path.join(os.path.dirname(raw.rstrip("/")) or ".", "splits", "mhr_" + RL["split"] + ".txt")) if l.strip()]
inside = set(split_ids)
counts = {}
for qid, q in QS.items():
    if qid not in inside: counts.setdefault(q["question_type"], {}).setdefault(norm(q["answer"]), 0); counts[q["question_type"]][norm(q["answer"])] += 1
f1_ans = {t: sorted(c, key=lambda a: (-c[a], a))[0] for t, c in counts.items()}
f1 = sum(norm(QS[q]["answer"]) == f1_ans[QS[q]["question_type"]] for q in split_ids)
f2 = sum(norm(QS[q]["answer"]) == "yes" for q in split_ids)
print(f"floors: F1 {f1}/{len(split_ids)} = {100*f1/len(split_ids):.1f}%, F2 {f2}/{len(split_ids)} = {100*f2/len(split_ids):.1f}%")
m = re.search(r"^\| all questions \(n=(\d+)\) \| ([0-9.]+)% \| ([0-9.]+)% \| ([0-9.]+%|–) \|$", report, re.M)
if not m or abs(float(m.group(2)) - pc(f1, len(split_ids))) > 1e-9 or abs(float(m.group(3)) - pc(f2, len(split_ids))) > 1e-9: bad("results: floor row")
if "B0" in RL["answers"]:
    v = answers[RL["answers"]["B0"]]
    if not m or m.group(4) == "–" or abs(float(m.group(4)[:-1]) - pc(sum(x["correct"] for x in v.values()), len(v))) > 1e-9: bad("results: B0 row")
    print(f"B0: accuracy {sum(x['correct'] for x in v.values())}/{len(v)}")
print("problems:", problems)
sys.exit(1 if problems else 0)
