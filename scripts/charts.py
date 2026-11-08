"""Draws the two EVAL.md charts as SVG from results/mhr.md, so they can't drift from the report.

Python standard library only. Usage: python3 -I scripts/charts.py [results/mhr.md] [docs/img]
"""
import os, re, sys

src = sys.argv[1] if len(sys.argv) > 1 else "results/mhr.md"
out = sys.argv[2] if len(sys.argv) > 2 else "docs/img"
report = open(src).read()

def section(title):
    return report.split(title, 1)[1]

def row_pct(part, system):
    m = re.search(r"^\| " + re.escape(system) + r" \| (\d+) \| ([0-9.]+)% \|", part, re.M)
    if not m:
        sys.exit(f"{src}: no row for {system}")
    return float(m.group(2)), int(m.group(1))

def diff(metric):
    m = re.search(r"^\| " + re.escape(metric) + r" \| ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]", report, re.M)
    if not m:
        sys.exit(f"{src}: no difference row for {metric}")
    return m.group(1), m.group(2), m.group(3)

ctx, ans = section("## 1. Context"), section("## 2. Answers")
ref = re.search(r"^\| all questions \(n=(\d+)\) \| ([0-9.]+)% \| ([0-9.]+)% \| ([0-9.]+)% \|$", report, re.M)
if not ref:
    sys.exit(f"{src}: no reference row")

CSS = """
  .viz { --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9;
         --base:#c3c2b7; --accent:#2a78d6; --deemph:#898781; --hatchbg:#fcfcfb; }
  @media (prefers-color-scheme: dark) {
    .viz { --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
           --base:#383835; --accent:#3987e5; --deemph:#898781; --hatchbg:#1a1a19; }
  }
  .bg { fill: var(--surface); }
  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  .title { font-size: 16px; font-weight: 600; fill: var(--ink); }
  .sub { font-size: 12.5px; fill: var(--ink2); }
  .lab { font-size: 13px; fill: var(--ink2); }
  .lab.hi { fill: var(--ink); font-weight: 600; }
  .val { font-size: 13px; fill: var(--ink2); font-variant-numeric: tabular-nums;
         paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }
  .val.hi { fill: var(--ink); font-weight: 600; }
  .tick { font-size: 11px; fill: var(--muted); }
  .note { font-size: 11.5px; fill: var(--ink2); }
  .ann { font-size: 12.5px; fill: var(--ink); font-weight: 600; }
  .annsub { font-size: 11.5px; fill: var(--ink2); }
  .grid { stroke: var(--grid); stroke-width: 1; }
  .baseline { stroke: var(--base); stroke-width: 1; }
  .bar { fill: var(--deemph); }
  .bar.hi { fill: var(--accent); }
  .bar.ref { fill: url(#hatch); }
  .hatchbg { fill: var(--hatchbg); }
  .hatchline { stroke: var(--deemph); stroke-width: 2; }
  .bracket { stroke: var(--ink2); stroke-width: 1.25; fill: none; }
"""

W, LABEL_X, X0, SCALE = 850, 300, 312, 3.2  # 100% = 320 px
ROW, BAR = 36, 20

def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def bar_path(x, y, w, h, r=4):
    r = min(r, w)
    return f"M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} Q{x + w},{y + h} {x + w - r},{y + h} H{x} Z"

def chart(name, title, subtitle, rows, bracket, note, desc):
    """rows: (label, value, kind) top to bottom, kind in {"", "hi", "ref"}; bracket: (row_a, row_b, line1, line2)."""
    top = 76
    h = top + ROW * len(rows) + 34 + (22 if note else 0)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" class="viz" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" aria-labelledby="t d">',
         f"<title id=\"t\">{esc(title)}</title><desc id=\"d\">{esc(desc)}</desc>",
         f"<style>{CSS}</style>",
         '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         '<rect class="hatchbg" width="6" height="6"/><line class="hatchline" x1="0" y1="0" x2="0" y2="6"/></pattern></defs>',
         f'<rect class="bg" width="{W}" height="{h}" rx="8"/>',
         f'<text class="title" x="20" y="30">{esc(title)}</text>',
         f'<text class="sub" x="20" y="50">{esc(subtitle)}</text>']
    bottom = top + ROW * len(rows)
    for p in (0, 25, 50, 75, 100):
        x = X0 + p * SCALE
        s.append(f'<line class="{"baseline" if p == 0 else "grid"}" x1="{x}" y1="{top - 6}" x2="{x}" y2="{bottom - 6}"/>')
        s.append(f'<text class="tick" x="{x}" y="{bottom + 10}" text-anchor="middle">{p}%</text>')
    ys = []
    for i, (label, v, kind) in enumerate(rows):
        y = top + i * ROW
        ys.append(y)
        hi = " hi" if kind == "hi" else ""
        s.append(f'<text class="lab{hi}" x="{LABEL_X}" y="{y + BAR / 2 + 4.5}" text-anchor="end">{esc(label)}</text>')
        s.append(f'<path class="bar{" " + kind if kind else ""}" d="{bar_path(X0, y, v * SCALE, BAR)}"/>')
        s.append(f'<text class="val{hi}" x="{X0 + v * SCALE + 8}" y="{y + BAR / 2 + 4.5}">{v:.1f}%{"*" if kind == "ref" else ""}</text>')
    a, b, l1, l2 = bracket
    bx = X0 + 100 * SCALE + 18
    y1, y2 = ys[a] + BAR / 2, ys[b] + BAR / 2
    s.append(f'<path class="bracket" d="M{bx - 6},{y1} H{bx} V{y2} H{bx - 6}"/>')
    s.append(f'<text class="ann" x="{bx + 10}" y="{(y1 + y2) / 2 - 2}">{esc(l1)}</text>')
    s.append(f'<text class="annsub" x="{bx + 10}" y="{(y1 + y2) / 2 + 14}">{esc(l2)}</text>')
    if note:
        s.append(f'<text class="note" x="20" y="{h - 14}">{esc(note)}</text>')
    s.append("</svg>")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    open(path, "w").write("\n".join(s) + "\n")
    print("wrote", path)

# 1. Finding the evidence
cov = {k: row_pct(ctx, k) for k in ("S", "B3", "B1", "B2")}
d, lo, hi_ = diff("All-evidence coverage")
chart("evidence-coverage.svg",
      "All-evidence coverage",
      f"Share of the {cov['S'][1]} answerable evaluation questions whose context holds every gold fact",
      [("Context layer (S)", cov["S"][0], "hi"),
       ("Hybrid retrieval + reranker (B3)", cov["B3"][0], ""),
       ("BM25 only (B1)", cov["B1"][0], ""),
       ("Dense retrieval only (B2)", cov["B2"][0], "")],
      (0, 1, f"{d} points", f"95% CI {lo} to {hi_}"),
      "",
      f"All-evidence coverage: S {cov['S'][0]}%, B3 {cov['B3'][0]}%, keyword-only B1 {cov['B1'][0]}%, semantic-only B2 {cov['B2'][0]}%. S minus B3: {d} points, 95% CI {lo} to {hi_}.")

# 2. From guessing to the ceiling
acc = {k: row_pct(ans, k) for k in ("S", "B3", "C1")}
n_all, f1, f2, b0 = int(ref.group(1)), float(ref.group(2)), float(ref.group(3)), float(ref.group(4))
d, lo, hi_ = diff("Accuracy")
chart("accuracy-ladder.svg",
      "Answer accuracy, from floors to the oracle ceiling",
      f"Exact-match accuracy on the {n_all} evaluation questions; same generator, prompt and evidence budget",
      [("Oracle: gold evidence only (C1)", acc["C1"][0], "ref"),
       ("Context layer (S)", acc["S"][0], "hi"),
       ("Hybrid retrieval + reranker (B3)", acc["B3"][0], ""),
       ("Closed-book, no retrieval (B0)", b0, ""),
       ("Majority answer per type (F1)", f1, ""),
       ("Always “Yes” (F2)", f2, "")],
      (1, 2, f"{d} points", f"95% CI {lo} to {hi_}"),
      f"* The oracle is measured on the {acc['C1'][1]} answerable questions only; every other bar is over all {n_all}.",
      f"Accuracy: gold-evidence ceiling C1 {acc['C1'][0]}% (answerable questions only), S {acc['S'][0]}%, B3 {acc['B3'][0]}%, "
      f"memory only B0 {b0}%, commonest answer per type F1 {f1}%, always Yes F2 {f2}%. S minus B3: {d} points, 95% CI {lo} to {hi_}.")
