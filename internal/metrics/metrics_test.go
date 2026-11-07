package metrics

import (
	"math"
	"testing"
)

func TestNormMHR(t *testing.T) {
	for in, want := range map[string]string{
		"Yes":                       "yes",
		"no.":                       "no",
		"  Sam Bankman-Fried ":      "sam bankmanfried",
		"Insufficient information.": "insufficient information",
	} {
		if got := NormMHR(in); got != want {
			t.Errorf("NormMHR(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestEMAndF1(t *testing.T) {
	if EM("The Beatles", []string{"Beatles"}, NormSQuAD) != 1 {
		t.Error("articles should be dropped by SQuAD normalisation")
	}
	if EM("No", []string{"no"}, NormMHR) != 1 {
		t.Error("MHR yes/no matching should ignore case")
	}
	if EM("Yes, it did", []string{"Yes"}, NormMHR) != 0 {
		t.Error("extra words are not an exact match")
	}
	// pred "new york city" vs gold "york city": precision 2/3, recall 1, F1 0.8
	if f := F1("New York City", []string{"York City"}); f < 0.799 || f > 0.801 {
		t.Errorf("F1 = %v, want 0.8", f)
	}
	if f := F1("Paris", []string{"London", "Paris"}); f != 1 {
		t.Errorf("F1 should take the best alias, got %v", f)
	}
}

func TestPairedBootstrap(t *testing.T) {
	a := []float64{1, 1, 1, 1}
	b := []float64{0, 0, 0, 0}
	d, lo, hi := PairedBootstrap(a, b, 1000)
	if d != 1 || lo != 1 || hi != 1 {
		t.Errorf("constant difference: got %v [%v, %v]", d, lo, hi)
	}
}

func TestSQuADUsesASCIIPunctuationOnly(t *testing.T) {
	if got := NormSQuAD("Côte d’Ivoire!"); got != "côte d’ivoire" {
		t.Errorf("official normalisation keeps non-ASCII punctuation, got %q", got)
	}
	if got := NormMHR("Côte d’Ivoire!"); got != "côte divoire" {
		t.Errorf("MHR normalisation strips Unicode punctuation, got %q", got)
	}
}

func TestMcNemar(t *testing.T) {
	// 10 items only a got right, 2 only b: p = 2·(C(12,0)+C(12,1)+C(12,2))/2^12 = 158/4096
	a := append(append(make([]float64, 0, 15), ones(10)...), 0, 0, 1, 1, 0)
	b := append(append(make([]float64, 0, 15), make([]float64, 10)...), 1, 1, 1, 1, 0)
	if x, y, p := McNemar(a, b); x != 10 || y != 2 || math.Abs(p-158.0/4096) > 1e-12 {
		t.Errorf("got %d %d p=%v, want 10 2 %v", x, y, p, 158.0/4096)
	}
	if _, _, p := McNemar([]float64{1, 0}, []float64{1, 0}); p != 1 {
		t.Errorf("no discordant items: p = %v, want 1", p)
	}
}

func ones(n int) []float64 {
	s := make([]float64, n)
	for i := range s {
		s[i] = 1
	}
	return s
}
