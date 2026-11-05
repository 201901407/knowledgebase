// Package split draws the ADR-0003 tuning and eval subsets.
//
// Sampling order is a seeded SHA-256 of each question id, so the lists are identical on
// every machine and Go version. The resulting id lists are committed (ADR-0003 section 1.6).
package split

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"

	"kb/internal/corpus"
)

// Seed is fixed before any system runs.
const Seed = "adr-0003"

func ordered(qs []*corpus.Question, salt string) []*corpus.Question {
	key := make(map[string]string, len(qs))
	for _, q := range qs {
		h := sha256.Sum256([]byte(Seed + "\x00" + salt + "\x00" + q.ID))
		key[q.ID] = hex.EncodeToString(h[:])
	}
	out := append([]*corpus.Question(nil), qs...)
	sort.Slice(out, func(i, j int) bool { return key[out[i].ID] < key[out[j].ID] })
	return out
}

// quotas allocates n across types in proportion to counts (largest remainder, ties by name).
func quotas(counts map[string]int, n int) map[string]int {
	total := 0
	types := make([]string, 0, len(counts))
	for t, c := range counts {
		total += c
		types = append(types, t)
	}
	sort.Strings(types)
	q := map[string]int{}
	rem := map[string]float64{}
	used := 0
	for _, t := range types {
		exact := float64(n) * float64(counts[t]) / float64(total)
		q[t] = int(exact)
		rem[t] = exact - float64(q[t])
		used += q[t]
	}
	sort.SliceStable(types, func(i, j int) bool { return rem[types[i]] > rem[types[j]] })
	for i := 0; used < n; i++ {
		q[types[i%len(types)]]++
		used++
	}
	return q
}

// take walks qs in order and picks questions while their type quota has room and their
// group hasn't been used. Picked groups are added to used.
func take(qs []*corpus.Question, quota map[string]int, used map[string]bool) ([]*corpus.Question, error) {
	got := map[string]int{}
	var out []*corpus.Question
	for _, q := range qs {
		if got[q.Type] >= quota[q.Type] || used[q.Group] {
			continue
		}
		used[q.Group] = true
		got[q.Type]++
		out = append(out, q)
	}
	for t, n := range quota {
		if got[t] < n {
			return nil, fmt.Errorf("type %s: only %d of %d available", t, got[t], n)
		}
	}
	return out, nil
}

// MHR: tuning has 25 of each type; eval has 300 in the dataset's type proportions. Both
// take at most one query per evidence-set group, and no group appears in both.
func MHR(set *corpus.Set) (tuning, eval []*corpus.Question, err error) {
	counts := map[string]int{}
	for _, q := range set.Questions {
		counts[q.Type]++
	}
	balanced := map[string]int{}
	for t := range counts {
		balanced[t] = 25
	}
	used := map[string]bool{}
	if tuning, err = take(ordered(set.Questions, "mhr-tuning"), balanced, used); err != nil {
		return nil, nil, err
	}
	eval, err = take(ordered(set.Questions, "mhr-eval"), quotas(counts, 300), used)
	return tuning, eval, err
}

// MuSiQue applies the ADR-0003 filters (at least 2 gold titles, no duplicate question text,
// at most one question per final sub-question) and draws n questions stratified by hop type.
func MuSiQue(set *corpus.Set, n int, salt string) ([]*corpus.Question, error) {
	seenText := map[string]bool{}
	var eligible []*corpus.Question
	for _, q := range set.Questions { // file order: the first copy of a duplicate text is kept
		if q.Titles < 2 || seenText[q.Text] {
			continue
		}
		seenText[q.Text] = true
		eligible = append(eligible, q)
	}
	// Reduce to one question per final sub-question first (the seeded order picks which),
	// so the hop strata are proportions of that de-duplicated population.
	var pool []*corpus.Question
	seenGroup := map[string]bool{}
	for _, q := range ordered(eligible, salt) {
		if !seenGroup[q.Group] {
			seenGroup[q.Group] = true
			pool = append(pool, q)
		}
	}
	counts := map[string]int{}
	for _, q := range pool {
		counts[q.Type]++
	}
	return take(pool, quotas(counts, n), map[string]bool{})
}
