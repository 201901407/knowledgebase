package main

import (
	"testing"

	"kb/internal/answer"
	"kb/internal/corpus"
)

func TestScoreRecordProvenance(t *testing.T) {
	q := &corpus.Question{ID: "q", Bench: "mhr", Type: "comparison", Answers: []string{"Yes"}}
	cite := func(valid bool) answer.Citation {
		return answer.Citation{H: "S1", Valid: valid, Loc: answer.Loc{DocID: "d"}}
	}
	rec := func(ans string, claims ...answer.Claim) GenRecord {
		return GenRecord{Output: answer.Output{Parsed: true, Answer: ans}, Claims: claims}
	}
	cases := []struct {
		name                       string
		r                          GenRecord
		claims, unsourced, invalid int
		clean, gated               float64
	}{
		{"abstention makes no factual claims", rec("Insufficient information.", answer.Claim{Text: "The evidence does not answer the question."}), 0, 0, 0, 0, 0},
		{"every claim sourced", rec("Yes", answer.Claim{Citations: []answer.Citation{cite(true)}}, answer.Claim{Citations: []answer.Citation{cite(true), cite(true)}}), 2, 0, 0, 1, 0},
		{"uncited conclusion", rec("Yes", answer.Claim{Citations: []answer.Citation{cite(true)}}, answer.Claim{Text: "So both agree."}), 2, 1, 0, 0, 0},
		{"only an invalid citation: shown as the abstention", rec("Yes", answer.Claim{Citations: []answer.Citation{cite(false)}}), 1, 1, 1, 0, 1},
		{"unparsed reply: shown as the abstention", GenRecord{}, 0, 0, 0, 0, 1},
	}
	for _, c := range cases {
		s := scoreRecord(q, c.r)
		if s.Claims != c.claims || s.Unsourced != c.unsourced || s.Invalid != c.invalid || s.Clean != c.clean || s.GateAbstain != c.gated {
			t.Errorf("%s: claims %d unsourced %d invalid %d clean %v gated %v", c.name, s.Claims, s.Unsourced, s.Invalid, s.Clean, s.GateAbstain)
		}
	}
}
