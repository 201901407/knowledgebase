#!/usr/bin/env python3
"""Peek at the candidate benchmark datasets downloaded by scripts/fetch_datasets.sh.

Read-only and standard library only. Files are parsed as plain data (json / csv); nothing from them is
evaluated or executed. Run with `python3 -I` so no modules are picked up from the current directory.

Examples (from the repo root):
    python3 -I scripts/peek_datasets.py                      # stats + 3 samples from every dataset
    python3 -I scripts/peek_datasets.py musique --n 10       # 10 samples from MuSiQue
    python3 -I scripts/peek_datasets.py multihop_rag --stats-only
    python3 -I scripts/peek_datasets.py --seed 7 > notes/peek_seed7.txt
"""
import argparse
import collections
import csv
import json
import random
import re
import statistics
import sys
import textwrap
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
WRAP = 110


# ---------- helpers ----------------------------------------------------------------------------

def header(title):
    print("\n" + "=" * WRAP + f"\n{title}\n" + "=" * WRAP)


def sub(title):
    print("\n" + f"--- {title} ".ljust(WRAP, "-"))


def wrap(text, indent="    ", limit=None):
    text = " ".join(str(text).split())
    if limit and len(text) > limit:
        text = text[:limit] + " ..."
    print(textwrap.fill(text, WRAP, initial_indent=indent, subsequent_indent=indent))


def dist(counter, total, limit=None):
    for key, n in counter.most_common(limit):
        print(f"    {str(key):<40} {n:>6}  ({100 * n / total:5.1f}%)")


def length_stats(name, values):
    if not values:
        return
    values = sorted(values)
    p90 = values[int(0.9 * (len(values) - 1))]
    print(f"    {name:<40} min {values[0]:>6}  median {int(statistics.median(values)):>6}  "
          f"p90 {p90:>6}  max {values[-1]:>6}")


def words(text):
    return len(str(text).split())


def require(path):
    if not path.exists():
        sys.exit(f"missing {path} - run scripts/fetch_datasets.sh first")
    return path


# ---------- MuSiQue ----------------------------------------------------------------------------

def peek_musique(n, rng, stats_only, variant):
    path = require(RAW / "musique" / "data" / f"musique_{variant}_v1.0_dev.jsonl")
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    header(f"MuSiQue ({variant}, dev) - {path.relative_to(RAW.parent.parent)}")

    hops = collections.Counter(r["id"].split("__")[0] for r in rows)
    answerable = collections.Counter(r["answerable"] for r in rows)
    sup_titles, para_words, paras_per_q = [], [], []
    pooled = set()
    for r in rows:
        paras_per_q.append(len(r["paragraphs"]))
        sup = [p for p in r["paragraphs"] if p["is_supporting"]]
        sup_titles.append(len({p["title"] for p in sup}))
        for p in r["paragraphs"]:
            para_words.append(words(p["paragraph_text"]))
            pooled.add((p["title"], p["paragraph_text"]))

    sub("Stats")
    print(f"    questions: {len(rows)}")
    print("    hop type (id prefix):")
    dist(hops, len(rows))
    print("    answerable:")
    dist(answerable, len(rows))
    print("    distinct titles among supporting paragraphs (= distinct gold documents per question):")
    dist(collections.Counter(sup_titles), len(rows))
    length_stats("paragraphs given per question", paras_per_q)
    length_stats("words per paragraph", para_words)
    print(f"    pooled corpus if all dev paragraphs are merged: {len(pooled)} unique paragraphs")

    if stats_only:
        return
    for r in rng.sample(rows, min(n, len(rows))):
        sub(f"Sample {r['id']}  answerable={r['answerable']}")
        wrap(f"Q: {r['question']}")
        wrap(f"A: {r['answer']}   aliases: {r.get('answer_aliases') or '-'}")
        print("    decomposition (gold reasoning chain):")
        for step in r["question_decomposition"]:
            idx = step.get("paragraph_support_idx")
            title = r["paragraphs"][idx]["title"] if idx is not None else "-"
            wrap(f"- {step['question']}  ->  {step['answer']}   [para {idx}: {title}]", indent="      ")
        print("    gold evidence (is_supporting = true):")
        for p in r["paragraphs"]:
            if p["is_supporting"]:
                wrap(f"[para {p['idx']}] {p['title']}: {p['paragraph_text']}", indent="      ", limit=400)


# ---------- MultiHop-RAG -----------------------------------------------------------------------

def peek_multihop_rag(n, rng, stats_only):
    queries = json.loads(require(RAW / "multihop_rag" / "MultiHopRAG.json").read_text())
    corpus = json.loads(require(RAW / "multihop_rag" / "corpus.json").read_text())
    header("MultiHop-RAG - data/raw/multihop_rag/{MultiHopRAG.json, corpus.json}")

    by_url = {d["url"]: d for d in corpus}
    types = collections.Counter(q["question_type"] for q in queries)
    ev_docs, missing_doc, fact_not_verbatim, total_facts = [], 0, 0, 0
    answers = collections.Counter()
    for q in queries:
        ev_docs.append(len({e["url"] for e in q["evidence_list"]}))
        answers[q["answer"]] += 1
        for e in q["evidence_list"]:
            total_facts += 1
            doc = by_url.get(e["url"])
            if doc is None:
                missing_doc += 1
            elif " ".join(e["fact"].split()) not in " ".join(doc["body"].split()):
                fact_not_verbatim += 1

    sub("Stats")
    print(f"    queries: {len(queries)}   corpus articles: {len(corpus)}")
    print("    question type:")
    dist(types, len(queries))
    print("    distinct gold documents per query:")
    dist(collections.Counter(ev_docs), len(queries))
    length_stats("words per article", [words(d["body"]) for d in corpus])
    print("    corpus sources (top 10):")
    dist(collections.Counter(d["source"] for d in corpus), len(corpus), limit=10)
    print(f"    evidence facts: {total_facts}  | url not in corpus: {missing_doc}  "
          f"| fact text not found verbatim in its article: {fact_not_verbatim}")
    print("    most common answers (short answers = easy to score, thin synthesis):")
    for a, c in answers.most_common(8):
        print(f"      {c:>5}  {a!r}")

    if stats_only:
        return
    for q in rng.sample(queries, min(n, len(queries))):
        sub(f"Sample  type={q['question_type']}")
        wrap(f"Q: {q['query']}")
        wrap(f"A: {q['answer']}")
        print("    gold evidence:")
        for e in q["evidence_list"]:
            in_corpus = "in corpus" if e["url"] in by_url else "NOT IN CORPUS"
            wrap(f"[{e['source']}, {e['published_at'][:10]}, {in_corpus}] {e['title']}", indent="      ")
            wrap(f"fact: {e['fact']}", indent="        ", limit=400)


# ---------- FRAMES -----------------------------------------------------------------------------

URL_RE = re.compile(r"https?://[^\s'\",\]]+")


def peek_frames(n, rng, stats_only):
    csv.field_size_limit(sys.maxsize)
    with require(RAW / "frames" / "test.tsv").open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    header("FRAMES (google/frames-benchmark) - data/raw/frames/test.tsv")

    def links(r):
        # wiki_links is a Python-list-looking string; extract URLs with a regex instead of evaluating it.
        return sorted(set(URL_RE.findall(r.get("wiki_links", ""))))

    reasoning = collections.Counter()
    for r in rows:
        for t in r["reasoning_types"].split("|"):
            reasoning[t.strip()] += 1

    sub("Stats")
    print(f"    questions: {len(rows)}")
    print("    gold Wikipedia articles per question:")
    dist(collections.Counter(len(links(r)) for r in rows), len(rows))
    print("    reasoning types (a question can have several):")
    dist(reasoning, len(rows))
    print(f"    distinct articles across all questions: {len({u for r in rows for u in links(r)})}")
    print("    note: gold evidence is article-level links to live Wikipedia (no passage labels, no pinned revision)")

    if stats_only:
        return
    for r in rng.sample(rows, min(n, len(rows))):
        sub(f"Sample #{r['']}  reasoning={r['reasoning_types']}")
        wrap(f"Q: {r['Prompt']}")
        wrap(f"A: {r['Answer']}")
        print("    gold evidence (articles):")
        for u in links(r):
            print(f"      {u}")


# ---------- FanOutQA ---------------------------------------------------------------------------

def leaf_evidence(sub_qs):
    for s in sub_qs:
        if s.get("evidence"):
            yield s["evidence"]
        yield from leaf_evidence(s.get("decomposition") or [])


def print_decomp(sub_qs, depth=0):
    for s in sub_qs:
        ev = s.get("evidence")
        src = f"  [wiki: {ev['title']}]" if ev else ""
        wrap(f"- {s['question']}  ->  {json.dumps(s['answer'], ensure_ascii=False)}{src}",
             indent="      " + "  " * depth, limit=300)
        print_decomp(s.get("decomposition") or [], depth + 1)


def peek_fanoutqa(n, rng, stats_only):
    rows = json.loads(require(RAW / "fanoutqa" / "fanout-final-dev.json").read_text())
    header("FanOutQA (dev) - data/raw/fanoutqa/fanout-final-dev.json")

    n_docs = [len({e["pageid"] for e in leaf_evidence(r["decomposition"])}) for r in rows]
    cats = collections.Counter(c for r in rows for c in r["categories"])
    ans_kind = collections.Counter(type(r["answer"]).__name__ for r in rows)

    sub("Stats")
    print(f"    questions: {len(rows)}")
    length_stats("distinct gold Wikipedia pages per question", n_docs)
    print("    answer shape:")
    dist(ans_kind, len(rows))
    print("    categories (top 10):")
    for c, k in cats.most_common(10):
        print(f"    {c:<40} {k:>6}")
    print("    note: gold evidence is page-level with pinned revision ids; corpus = Wikipedia snapshot (not downloaded)")

    if stats_only:
        return
    for r in rng.sample(rows, min(n, len(rows))):
        sub(f"Sample {r['id']}  categories={r['categories']}")
        wrap(f"Q: {r['question']}")
        wrap(f"A: {json.dumps(r['answer'], ensure_ascii=False)}", limit=500)
        print("    human decomposition with gold evidence:")
        print_decomp(r["decomposition"])


# ---------- main -------------------------------------------------------------------------------

def main():
    names = ["musique", "multihop_rag", "frames", "fanoutqa"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", metavar="dataset", help=f"any of {names} (default: all)")
    ap.add_argument("--n", type=int, default=3, help="samples per dataset (default 3)")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    ap.add_argument("--stats-only", action="store_true", help="print stats, no samples")
    ap.add_argument("--musique-variant", choices=["ans", "full"], default="ans",
                    help="'ans' = answerable only, 'full' = answerable + unanswerable pairs")
    args = ap.parse_args()
    unknown = [d for d in args.datasets if d not in names]
    if unknown:
        ap.error(f"unknown dataset(s) {unknown}; choose from {names}")

    for name in args.datasets or names:
        rng = random.Random(f"{args.seed}:{name}")  # independent, reproducible stream per dataset
        if name == "musique":
            peek_musique(args.n, rng, args.stats_only, args.musique_variant)
        elif name == "multihop_rag":
            peek_multihop_rag(args.n, rng, args.stats_only)
        elif name == "frames":
            peek_frames(args.n, rng, args.stats_only)
        elif name == "fanoutqa":
            peek_fanoutqa(args.n, rng, args.stats_only)


if __name__ == "__main__":
    main()
