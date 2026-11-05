#!/usr/bin/env python3
"""Rule-based quality checks for the candidate benchmarks (MuSiQue, MultiHop-RAG).

Deterministic, read-only, standard library only. Files are parsed as plain JSON; nothing in them is executed.
Each check flags items that *may* be broken; a flag is a lead for review, not proof of an error.

Usage (from the repo root):
    python3 -I scripts/check_datasets.py                 # both datasets, summary to stdout
    python3 -I scripts/check_datasets.py musique

Flagged item ids are written to data/checks/<dataset>_flags.jsonl for later review.
"""
import collections
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "checks"


def norm(text):
    """SQuAD-style normalisation: lowercase, drop punctuation and articles, squash whitespace."""
    text = str(text).lower()
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains(haystack, needle):
    """Whole-token containment of normalised needle in normalised haystack."""
    n, h = norm(needle), norm(haystack)
    return bool(n) and f" {n} " in f" {h} "


def report(name, results, total, by_group=None):
    """results: {check_name: set(item ids)}; by_group: {item id: group label} for per-group rates."""
    print(f"\n  {'check':<52} {'flagged':>8} {'rate':>7}")
    for check, ids in results.items():
        print(f"  {check:<52} {len(ids):>8} {100 * len(ids) / total:>6.1f}%")
    if by_group:
        groups = collections.Counter(by_group.values())
        print(f"\n  flag rate by group (any flag):")
        any_flag = set().union(*results.values())
        for g in sorted(groups):
            n = groups[g]
            k = sum(1 for i in any_flag if by_group.get(i) == g)
            print(f"    {g:<20} {k:>5} / {n:<5} {100 * k / n:>6.1f}%")
    flagged_any = set().union(*results.values())
    print(f"\n  items with at least one flag: {len(flagged_any)} / {total} ({100 * len(flagged_any) / total:.1f}%)")


def write_flags(name, results):
    OUT.mkdir(parents=True, exist_ok=True)
    per_item = collections.defaultdict(list)
    for check, ids in results.items():
        for i in ids:
            per_item[i].append(check)
    path = OUT / f"{name}_flags.jsonl"
    with path.open("w") as f:
        for i in sorted(per_item):
            f.write(json.dumps({"id": i, "flags": sorted(per_item[i])}) + "\n")
    print(f"  flagged ids -> {path.relative_to(ROOT)}")


# ---------- MuSiQue ----------------------------------------------------------------------------

def check_musique():
    path = RAW / "musique" / "data" / "musique_ans_v1.0_dev.jsonl"
    rows = [json.loads(l) for l in path.open() if l.strip()]
    print(f"\n=== MuSiQue (ans, dev): {len(rows)} questions ===")

    r = {k: set() for k in [
        "1 final answer not found in supporting paragraphs",
        "2 a step's answer not found in its own paragraph",
        "3 bridge join weak (#k answer absent from next step's paragraph)",
        "4 fewer than 2 distinct gold documents (titles)",
        "5 gold paragraphs != decomposition paragraphs",
        "6 final answer leaked in question text",
        "7 duplicate question text",
    ]}
    keys = list(r)
    hop = {}
    seen = collections.Counter(norm(x["question"]) for x in rows)

    for x in rows:
        qid = x["id"]
        hop[qid] = qid.split("__")[0]
        paras = x["paragraphs"]
        sup = [p for p in paras if p["is_supporting"]]
        sup_text = " ".join(p["paragraph_text"] + " " + p["title"] for p in sup)
        answers = [x["answer"]] + list(x.get("answer_aliases") or [])
        steps = x["question_decomposition"]

        if not any(contains(sup_text, a) for a in answers):
            r[keys[0]].add(qid)

        for s in steps:
            p = paras[s["paragraph_support_idx"]]
            if not contains(p["paragraph_text"] + " " + p["title"], s["answer"]):
                r[keys[1]].add(qid)
                break

        for s in steps:
            p = paras[s["paragraph_support_idx"]]
            ptext = p["paragraph_text"] + " " + p["title"]
            for k in re.findall(r"#(\d)", s["question"]):
                bridge = steps[int(k) - 1]["answer"]
                if not contains(ptext, bridge):
                    r[keys[2]].add(qid)

        if len({p["title"] for p in sup}) < 2:
            r[keys[3]].add(qid)

        if {p["idx"] for p in sup} != {s["paragraph_support_idx"] for s in steps}:
            r[keys[4]].add(qid)

        if any(contains(x["question"], a) for a in answers):
            r[keys[5]].add(qid)

        if seen[norm(x["question"])] > 1:
            r[keys[6]].add(qid)

    report("musique", r, len(rows), by_group=hop)
    write_flags("musique", r)
    return r, rows


# ---------- MultiHop-RAG -----------------------------------------------------------------------

def check_multihop_rag():
    queries = json.loads((RAW / "multihop_rag" / "MultiHopRAG.json").read_text())
    corpus = json.loads((RAW / "multihop_rag" / "corpus.json").read_text())
    by_url = {d["url"]: d for d in corpus}
    print(f"\n=== MultiHop-RAG: {len(queries)} queries, {len(corpus)} articles ===")

    r = {k: set() for k in [
        "1 evidence url missing from corpus",
        "2 evidence fact not verbatim in its article",
        "3 non-null query with < 2 distinct gold documents",
        "4 null query with evidence, or non-null with 'insufficient'",
        "5 entity answer not found in any evidence article",
        "6 final answer leaked in query text",
        "7 duplicate query text",
        "8 same article listed twice in one query's evidence",
    ]}
    keys = list(r)
    qtype = {}
    seen = collections.Counter(norm(q["query"]) for q in queries)
    yes_no_forms = collections.Counter()

    for i, q in enumerate(queries):
        qid = f"mhr_{i:04d}"
        qtype[qid] = q["question_type"]
        ev = q["evidence_list"]
        ans = q["answer"]
        is_null = q["question_type"] == "null_query"
        is_yes_no = norm(ans) in {"yes", "no"}
        if is_yes_no:
            yes_no_forms[ans] += 1

        for e in ev:
            doc = by_url.get(e["url"])
            if doc is None:
                r[keys[0]].add(qid)
            elif " ".join(e["fact"].split()) not in " ".join(doc["body"].split()):
                r[keys[1]].add(qid)

        urls = [e["url"] for e in ev]
        if not is_null and len(set(urls)) < 2:
            r[keys[2]].add(qid)
        if len(urls) != len(set(urls)):
            r[keys[7]].add(qid)

        says_insufficient = "insufficient" in norm(ans)
        if (is_null and (ev or not says_insufficient)) or (not is_null and says_insufficient):
            r[keys[3]].add(qid)

        if not is_null and not is_yes_no and not says_insufficient:
            bodies = " ".join(by_url[u]["body"] + " " + by_url[u]["title"] for u in urls if u in by_url)
            if not contains(bodies, ans):
                r[keys[4]].add(qid)

        if not is_null and not is_yes_no and contains(q["query"], ans):
            r[keys[5]].add(qid)

        if seen[norm(q["query"])] > 1:
            r[keys[6]].add(qid)

    report("multihop_rag", r, len(queries), by_group=qtype)
    print(f"\n  yes/no answer spellings (inconsistent casing): {dict(yes_no_forms)}")
    write_flags("multihop_rag", r)
    return r, queries


def main():
    which = sys.argv[1:] or ["musique", "multihop_rag"]
    for name in which:
        if name == "musique":
            check_musique()
        elif name == "multihop_rag":
            check_multihop_rag()
        else:
            sys.exit(f"unknown dataset {name!r}; choose musique or multihop_rag")


if __name__ == "__main__":
    main()
