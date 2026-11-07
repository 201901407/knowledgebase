package answer

import (
	"strings"
	"testing"

	"kb/internal/textproc"
)

func TestParse(t *testing.T) {
	o := Parse("ANSWER: Yes\nEXPLANATION: It rose in 2023 [S1].")
	if !o.Parsed || o.Answer != "Yes" || o.Explanation != "It rose in 2023 [S1]." {
		t.Errorf("got %+v", o)
	}
	if Parse("Yes, because [S1].").Parsed {
		t.Error("output without the format must not parse")
	}
}

func TestClaims(t *testing.T) {
	c := Context{Handles: []Handle{
		{H: "S1", Loc: Loc{DocID: "d1", Start: 0, End: 10}},
		{H: "S2", Loc: Loc{DocID: "d2", Start: 5, End: 9}},
	}}
	cl := Claims("A happened [S1][S2]. B followed. [S9] C was true [S2, S1].", c)
	if len(cl) != 3 {
		t.Fatalf("want 3 claims (citation-only fragment joins the previous one), got %d: %+v", len(cl), cl)
	}
	if len(cl[0].Citations) != 2 || !cl[0].Citations[1].Valid || cl[0].Citations[1].DocID != "d2" {
		t.Errorf("claim 0: %+v", cl[0])
	}
	if len(cl[1].Citations) != 1 || cl[1].Citations[0].Valid {
		t.Errorf("claim 1 should carry one invalid citation (S9): %+v", cl[1])
	}
	if len(cl[2].Citations) != 2 {
		t.Errorf("comma-separated handles: %+v", cl[2])
	}
}

func TestLocOfCountsCodePoints(t *testing.T) {
	text := "It’s “big”. Next one."
	b := len("It’s “big”. ") // byte offset of "Next"
	l := LocOf("d", text, b, len(text))
	if r := []rune(text); string(r[l.Start:l.End]) != "Next one." {
		t.Errorf("code-point slice = %q", string(r[l.Start:l.End]))
	}
	if l.Start == b {
		t.Error("expected code-point offset to differ from byte offset for non-ASCII text")
	}
}

// chunkOf makes a one-sentence chunk over text[start:end] for Build tests.
func chunkOf(doc string, ord, start, end, tokens int) textproc.Chunk {
	return textproc.Chunk{DocID: doc, Ord: ord, Start: start, End: end, Tokens: tokens,
		Sentences: []textproc.Range{{Start: start, End: end}}}
}

func TestBuildHeaderOncePerDocument(t *testing.T) {
	a, b := "Alpha one. Alpha two.", "Beta one."
	ha, hb := "A · src · 2023-01-01", "B · src · 2023-01-02"
	ps := []Passage{
		{ha, a, chunkOf("a", 1, 11, 21, 5)}, // taken first: document a leads
		{hb, b, chunkOf("b", 0, 0, 9, 4)},
		{ha, a, chunkOf("a", 0, 0, 10, 5)}, // same document: no second header
	}
	c := Build(ps, 1000)
	if want := textproc.Count(ha) + textproc.Count(hb) + 14; c.EvidenceTokens != want {
		t.Errorf("evidence tokens = %d, want %d (each header once)", c.EvidenceTokens, want)
	}
	if got := strings.Join(c.ChunkIDs, ","); got != "a#1,b#0,a#0" {
		t.Errorf("chunk ids = %s, want the order taken", got)
	}
	want := "Source: " + ha + "\n[S1] Alpha one.\n[S2] Alpha two.\n\nSource: " + hb + "\n[S3] Beta one.\n\n"
	if c.Body != want {
		t.Errorf("body =\n%s\nwant\n%s", c.Body, want)
	}
	if c.Handles[0].Start != 0 || c.Handles[1].Start != 11 || c.Handles[2].DocID != "b" {
		t.Errorf("handles follow the display order: %+v", c.Handles)
	}
}

func TestBuildSkipsWhatDoesNotFit(t *testing.T) {
	a, b := "Alpha one. Alpha two.", "Beta one."
	ha, hb := "A", "B"
	ps := []Passage{
		{ha, a, chunkOf("a", 0, 0, 10, 5)},
		{hb, b, chunkOf("b", 0, 0, 9, 50)},  // too big: skipped
		{ha, a, chunkOf("a", 1, 11, 21, 5)}, // fits because a's header is already paid
	}
	budget := textproc.Count(ha) + 10
	c := Build(ps, budget)
	if got := strings.Join(c.ChunkIDs, ","); got != "a#0,a#1" || !c.Truncated || c.EvidenceTokens != budget {
		t.Errorf("got ids %s truncated %v tokens %d", got, c.Truncated, c.EvidenceTokens)
	}
}

func TestShownGate(t *testing.T) {
	ok, bad := Citation{H: "S1", Valid: true}, Citation{H: "S9"}
	o := Output{Parsed: true, Answer: "Yes", Explanation: "x"}
	claims := []Claim{
		{Text: "A [S1][S9].", Citations: []Citation{ok, bad}}, // kept, without the invalid citation
		{Text: "So both agree."},                              // no citation: removed
		{Text: "B [S9].", Citations: []Citation{bad}},         // only an invalid citation: removed
	}
	shown, kept, removed := Shown(o, claims)
	if shown.Answer != "Yes" || removed != 2 || len(kept) != 1 || len(kept[0].Citations) != 1 || !kept[0].Citations[0].Valid {
		t.Errorf("got answer %q removed %d kept %+v", shown.Answer, removed, kept)
	}
	shown, kept, removed = Shown(o, claims[1:])
	if !IsAbstention(shown.Answer) || shown.Explanation != AbstainExplanation || kept != nil || removed != 2 {
		t.Errorf("no sourced sentence left: want the abstention, got %+v removed %d", shown, removed)
	}
	abst := Output{Parsed: true, Answer: "insufficient information", Explanation: AbstainExplanation}
	if shown, _, removed = Shown(abst, []Claim{{Text: AbstainExplanation}}); shown != abst || removed != 0 {
		t.Errorf("an abstention is shown as it is: %+v removed %d", shown, removed)
	}
	if shown, _, _ = Shown(Output{}, nil); !IsAbstention(shown.Answer) {
		t.Errorf("an unparsed reply is shown as the abstention: %+v", shown)
	}
}

func TestStripHandles(t *testing.T) {
	if got := StripHandles("So the first came before the second [S2][S7]."); got != "So the first came before the second." {
		t.Errorf("got %q", got)
	}
	if got := StripHandles("A [S1, S3] and B [S4] ."); got != "A and B." {
		t.Errorf("got %q", got)
	}
}
