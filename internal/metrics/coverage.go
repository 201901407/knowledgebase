package metrics

import (
	"sort"
	"unicode/utf8"

	"kb/internal/corpus"
)

// Covered reports, for each gold span, whether at least half of its characters (code points,
// ADR-0005 section 2.6) lie inside the union of the given chunk spans (ADR-0002 section 6).
// All spans are in-memory byte spans on rune boundaries; text returns a document's text.
func Covered(gold, chunks []corpus.Span, text func(docID string) string) []bool {
	byDoc := map[string][]corpus.Span{}
	for _, c := range chunks {
		byDoc[c.DocID] = append(byDoc[c.DocID], c)
	}
	for id, cs := range byDoc {
		byDoc[id] = merge(cs)
	}
	out := make([]bool, len(gold))
	for i, g := range gold {
		t := text(g.DocID)
		total := utf8.RuneCountInString(t[g.Start:g.End])
		if total == 0 {
			continue
		}
		in := 0
		for _, c := range byDoc[g.DocID] {
			if s, e := max(c.Start, g.Start), min(c.End, g.End); s < e {
				in += utf8.RuneCountInString(t[s:e])
			}
		}
		out[i] = 2*in >= total
	}
	return out
}

// merge returns the union of spans (all from one document) as sorted, disjoint spans.
func merge(cs []corpus.Span) []corpus.Span {
	cs = append([]corpus.Span(nil), cs...)
	sort.Slice(cs, func(i, j int) bool { return cs[i].Start < cs[j].Start })
	var out []corpus.Span
	for _, c := range cs {
		if n := len(out); n > 0 && c.Start <= out[n-1].End {
			out[n-1].End = max(out[n-1].End, c.End)
			continue
		}
		out = append(out, c)
	}
	return out
}

// Context holds ADR-0007 section 5's context metrics for one answerable question.
type Context struct {
	AllEvidence float64 // 1 if every gold document has a covered gold span in the context
	Recall      float64 // share of gold spans covered by the context
	Hits10      float64 // share of gold spans covered by the top 10 ranked chunks
	MRR10       float64 // 1 / rank of the first top-10 chunk that alone covers a gold span
}

// ContextMetrics scores one question. ctx is the assembled context's chunks; ranked is the
// final ranked list before the budget. Callers skip questions without gold spans.
func ContextMetrics(gold, ctx, ranked []corpus.Span, text func(string) string) Context {
	var m Context
	cov := Covered(gold, ctx, text)
	docs := map[string]bool{}
	for i, g := range gold {
		if _, seen := docs[g.DocID]; !seen {
			docs[g.DocID] = false
		}
		if cov[i] {
			docs[g.DocID] = true
			m.Recall++
		}
	}
	m.Recall /= float64(len(gold))
	m.AllEvidence = 1
	for _, ok := range docs {
		if !ok {
			m.AllEvidence = 0
		}
	}
	top := ranked[:min(10, len(ranked))]
	for _, c := range Covered(gold, top, text) {
		if c {
			m.Hits10++
		}
	}
	m.Hits10 /= float64(len(gold))
	for r, c := range top {
		if any(Covered(gold, []corpus.Span{c}, text)) {
			m.MRR10 = 1 / float64(r+1)
			break
		}
	}
	return m
}

func any(bs []bool) bool {
	for _, b := range bs {
		if b {
			return true
		}
	}
	return false
}
