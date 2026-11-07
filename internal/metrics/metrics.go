// Package metrics implements the deterministic ADR-0003 metrics.
package metrics

import (
	"math"
	"math/rand/v2"
	"regexp"
	"sort"
	"strings"
	"unicode"
)

// stripUnicodePunct removes every Unicode punctuation and symbol character.
func stripUnicodePunct(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsPunct(r) || unicode.IsSymbol(r) {
			return -1
		}
		return r
	}, s)
}

// asciiPunct is Python's string.punctuation, as used by the official SQuAD/MuSiQue script.
const asciiPunct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

func stripASCIIPunct(s string) string {
	return strings.Map(func(r rune) rune {
		if strings.ContainsRune(asciiPunct, r) {
			return -1
		}
		return r
	}, s)
}

// NormMHR lower-cases, strips punctuation and collapses whitespace (ADR-0003 section 3.3).
// Unicode punctuation is stripped too, since news text and model output use curly quotes.
func NormMHR(s string) string {
	return strings.Join(strings.Fields(stripUnicodePunct(strings.ToLower(s))), " ")
}

var articles = regexp.MustCompile(`\b(a|an|the)\b`)

// NormSQuAD is the official MuSiQue/SQuAD normalisation: lower-case, strip ASCII
// punctuation, drop articles, collapse whitespace.
func NormSQuAD(s string) string {
	s = stripASCIIPunct(strings.ToLower(s))
	s = articles.ReplaceAllString(s, " ")
	return strings.Join(strings.Fields(s), " ")
}

// EM is 1 if the prediction matches any gold answer after norm.
func EM(pred string, golds []string, norm func(string) string) float64 {
	p := norm(pred)
	for _, g := range golds {
		if p == norm(g) {
			return 1
		}
	}
	return 0
}

// F1 is the best token-level F1 over the gold answers (SQuAD normalisation).
func F1(pred string, golds []string) float64 {
	best := 0.0
	pt := strings.Fields(NormSQuAD(pred))
	for _, g := range golds {
		gt := strings.Fields(NormSQuAD(g))
		if len(pt) == 0 || len(gt) == 0 {
			if len(pt) == len(gt) {
				best = max(best, 1)
			}
			continue
		}
		count := map[string]int{}
		for _, t := range gt {
			count[t]++
		}
		common := 0
		for _, t := range pt {
			if count[t] > 0 {
				common++
				count[t]--
			}
		}
		if common == 0 {
			continue
		}
		prec := float64(common) / float64(len(pt))
		rec := float64(common) / float64(len(gt))
		best = max(best, 2*prec*rec/(prec+rec))
	}
	return best
}

// Mean of xs.
func Mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

// PairedBootstrap returns the mean of a[i]-b[i] and its 95% percentile interval over
// resamples of question indices (ADR-0003 section 4). The seed is fixed.
func PairedBootstrap(a, b []float64, resamples int) (diff, lo, hi float64) {
	n := len(a)
	d := make([]float64, n)
	for i := range a {
		d[i] = a[i] - b[i]
	}
	diff = Mean(d)
	rng := rand.New(rand.NewPCG(3, 7))
	stats := make([]float64, resamples)
	for r := range stats {
		s := 0.0
		for i := 0; i < n; i++ {
			s += d[rng.IntN(n)]
		}
		stats[r] = s / float64(n)
	}
	sort.Float64s(stats)
	return diff, stats[int(0.025*float64(resamples))], stats[int(0.975*float64(resamples))-1]
}

// McNemar is the exact two-sided McNemar test for paired binary outcomes (ADR-0003 section 4).
// onlyA counts items where a is 1 and b is 0, onlyB the reverse. With no real difference the
// discordant items split 50/50, so p = 2·P(X ≤ min(onlyA, onlyB)) for X ~ Binomial(n, 1/2),
// n = onlyA + onlyB, capped at 1.
func McNemar(a, b []float64) (onlyA, onlyB int, p float64) {
	for i := range a {
		switch {
		case a[i] == 1 && b[i] == 0:
			onlyA++
		case a[i] == 0 && b[i] == 1:
			onlyB++
		}
	}
	n, k := onlyA+onlyB, min(onlyA, onlyB)
	lnN, _ := math.Lgamma(float64(n + 1))
	for i := 0; i <= k; i++ {
		li, _ := math.Lgamma(float64(i + 1))
		lr, _ := math.Lgamma(float64(n - i + 1))
		p += math.Exp(lnN - li - lr - float64(n)*math.Ln2)
	}
	return onlyA, onlyB, math.Min(1, 2*p)
}
