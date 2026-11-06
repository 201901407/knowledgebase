package metrics

import (
	"strings"
	"testing"

	"kb/internal/corpus"
)

func span(doc string, s, e int) corpus.Span { return corpus.Span{DocID: doc, Start: s, End: e} }

func TestCoveredHalfRuleCountsCodePoints(t *testing.T) {
	// "ééééab": 6 code points in 10 bytes (each é is 2 bytes; 'a' is byte 8, 'b' byte 9).
	text := "ééééab"
	texts := func(string) string { return text }
	gold := []corpus.Span{span("d", 0, 10)}
	// Bytes 6..10 hold 3 of 6 code points (exactly half) but only 4 of 10 bytes:
	// counting characters says covered, counting bytes would not.
	if got := Covered(gold, []corpus.Span{span("d", 6, 10)}, texts); !got[0] {
		t.Error("3 of 6 code points is half: should be covered")
	}
	// Bytes 0..4 hold 2 of 6 code points: under half.
	if got := Covered(gold, []corpus.Span{span("d", 0, 4)}, texts); got[0] {
		t.Error("2 of 6 code points is under half: should not be covered")
	}
}

func TestCoveredUsesUnionOfChunks(t *testing.T) {
	text := strings.Repeat("x", 100)
	texts := func(string) string { return text }
	gold := []corpus.Span{span("d", 40, 60)} // 20 chars
	// Two adjacent chunks, each holding 6 of its chars: 12 of 20 together.
	chunks := []corpus.Span{span("d", 0, 46), span("d", 54, 100)}
	if !Covered(gold, chunks, texts)[0] {
		t.Error("12 of 20 chars across two chunks should be covered")
	}
	if Covered(gold, chunks[:1], texts)[0] {
		t.Error("6 of 20 chars should not be covered")
	}
	// Overlapping chunks must not double-count.
	if Covered(gold, []corpus.Span{span("d", 40, 48), span("d", 40, 48)}, texts)[0] {
		t.Error("the same 8 chars twice is still 8 of 20")
	}
	// A chunk from another document never counts.
	if Covered(gold, []corpus.Span{span("other", 0, 100)}, texts)[0] {
		t.Error("chunks from other documents must not cover")
	}
}

func TestContextMetrics(t *testing.T) {
	text := strings.Repeat("x", 300)
	texts := func(string) string { return text }
	// Two gold docs; doc a has two gold spans.
	gold := []corpus.Span{span("a", 0, 10), span("a", 100, 110), span("b", 0, 10)}
	ctx := []corpus.Span{span("a", 0, 50)} // covers a's first span only
	ranked := []corpus.Span{span("c", 0, 50), span("a", 90, 120), span("a", 0, 50)}
	m := ContextMetrics(gold, ctx, ranked, texts)
	if m.AllEvidence != 0 {
		t.Error("doc b is missing: all-evidence must be 0")
	}
	if m.Recall < 0.333 || m.Recall > 0.334 {
		t.Errorf("recall = %v, want 1/3", m.Recall)
	}
	if m.Hits10 < 0.666 || m.Hits10 > 0.667 {
		t.Errorf("hits@10 = %v, want 2/3", m.Hits10)
	}
	if m.MRR10 != 0.5 {
		t.Errorf("MRR@10 = %v, want 1/2 (first covering chunk at rank 2)", m.MRR10)
	}
	m = ContextMetrics(gold, []corpus.Span{span("a", 0, 10), span("b", 0, 10)}, ranked, texts)
	if m.AllEvidence != 1 {
		t.Error("one covered span per gold document is all-evidence coverage")
	}
}
