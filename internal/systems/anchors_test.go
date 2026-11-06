package systems

import (
	"reflect"
	"testing"
)

func TestAnchors(t *testing.T) {
	for q, want := range map[string][]string{
		// quoted sources and titles; possessives are not quotes
		"Does the 'Fortune' article suggest that Beyoncé's 'Renaissance' concert film was less successful than Taylor Swift's 'The Eras Tour'?": {
			"Fortune", "Beyoncé", "Renaissance", "Taylor Swift", "The Eras Tour"},
		// dates in full; names with a possessive end and drop it
		"After the TechCrunch report on October 7, 2023, concerning Dave Clark's comments on Flexport, was there a change?": {
			"TechCrunch", "October 7, 2023", "Dave Clark", "Flexport"},
		// plural possessive; a possessive splits two names
		"Does 'The Age' say Australia's Davis Cup team, unlike the Buffalo Bills' defense, improved?": {
			"The Age", "Australia", "Davis Cup", "Buffalo Bills"},
		// connector words inside names; first word skipped; ISO dates and years
		"Which company did the Bank of America report name on 2023-10-05, after its 2021 results?": {
			"Bank of America", "2023-10-05", "2021"},
		// MuSiQue style: the first word is skipped, a lone name is kept
		"Who is the spouse of the Green performer?":            {"Green"},
		"Who is the grandmother of Philippe, Duke of Orléans?": {"Philippe", "Duke of Orléans"},
		// curly quotes, and repeats (ignoring case) are dropped
		"Did “The Verge” and The Verge agree?": {"The Verge"},
		"how many legs does a spider have?":    nil,
		// "and" joins separate names; it isn't a connector
		"Was it reported by both TechCrunch and The Verge?": {"TechCrunch", "The Verge"},
	} {
		if got := Anchors(q); !reflect.DeepEqual(got, want) {
			t.Errorf("Anchors(%q)\n got %q\nwant %q", q, got, want)
		}
	}
}

func TestRuleNeed(t *testing.T) {
	anchors := []string{"Fortune", "Taylor Swift", "The Independent - Life and Style"}
	// covered ignores case and apostrophe style; missing anchors join in question order
	if got := RuleNeed(anchors, []string{"fortune review of renaissance", "Taylor Swift Eras Tour earnings"}); got != "The Independent - Life and Style" {
		t.Errorf("got %q", got)
	}
	if got := RuleNeed(anchors, []string{"Fortune and Taylor Swift in The Independent - Life and Style"}); got != "" {
		t.Errorf("all covered: got %q", got)
	}
	if got := RuleNeed(anchors, nil); got != "Fortune Taylor Swift The Independent - Life and Style" {
		t.Errorf("none covered: got %q", got)
	}
	// punctuation and spacing are ignored, but words must match whole
	if got := RuleNeed([]string{"The Independent - Life and Style", "FTX"}, []string{"The Independent Life and Style piece", "FTXs collapse"}); got != "FTX" {
		t.Errorf("punctuation-insensitive, whole words: got %q", got)
	}
	// an anchor split across two needs is not covered
	if got := RuleNeed([]string{"Taylor Swift"}, []string{"Taylor", "Swift"}); got != "Taylor Swift" {
		t.Errorf("split across needs: got %q", got)
	}
}

func TestNames(t *testing.T) {
	for _, c := range []struct {
		text, phrase string
		want         bool
	}{
		{"What did TechCrunch report on OpenAI?", "TechCrunch", true},
		{"the independent life and style view", "The Independent - Life and Style", true}, // punctuation and case ignored
		{"Techcrunchy news", "TechCrunch", false},                                         // whole words only
		{"anything", "", false}, // an empty source names nothing
	} {
		if got := Names(c.text, c.phrase); got != c.want {
			t.Errorf("Names(%q, %q) = %v, want %v", c.text, c.phrase, got, c.want)
		}
	}
}
