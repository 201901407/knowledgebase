package answer

import "testing"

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
