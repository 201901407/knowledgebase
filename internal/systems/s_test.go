package systems

import (
	"reflect"
	"testing"
)

func TestParseNeeds(t *testing.T) {
	cases := []struct {
		reply string
		want  []string
		ok    bool
	}{
		{`{"needs": ["Fortune Renaissance box office", "Independent Eras Tour"]}`, []string{"Fortune Renaissance box office", "Independent Eras Tour"}, true},
		{"Sure:\n```json\n{\"needs\": [\" a \", \"A\", \"\", \"b\"]}\n```", []string{"a", "b"}, true}, // fenced, trimmed, repeats and empties dropped
		{`{"needs": ["1","2","3","4","5"]}`, []string{"1", "2", "3", "4"}, true},                      // capped at 4
		{`{"needs": []}`, nil, false},
		{`no json here`, nil, false},
		{`{"needs": "not a list"}`, nil, false},
	}
	for _, c := range cases {
		got, ok := ParseNeeds(c.reply)
		if !reflect.DeepEqual(got, c.want) || ok != c.ok {
			t.Errorf("ParseNeeds(%q) = %q, %v; want %q, %v", c.reply, got, ok, c.want, c.ok)
		}
	}
}

func TestBuildPlan(t *testing.T) {
	q := "Did 'Fortune' and 'The Age' agree?"
	p := BuildPlan(q, `{"needs": ["Fortune view", "Did 'Fortune' and 'The Age' agree?"]}`)
	want := []Query{{"Fortune view", "need"}, {"The Age", "rule"}, {q, "original"}}
	if !reflect.DeepEqual(p.Queries, want) || p.Fallback {
		t.Errorf("queries = %+v\nwant      %+v", p.Queries, want) // a need equal to the question isn't repeated
	}
	p = BuildPlan(q, "garbage")
	if !p.Fallback || !reflect.DeepEqual(p.Queries, []Query{{q, "original"}}) {
		t.Errorf("fallback should search only the original question, got %+v", p) // no rule need on fallback
	}
}

func TestRoundRobin(t *testing.T) {
	got := RoundRobin([][]string{{"a", "b", "c"}, {"x", "a"}, {"y"}})
	want := []string{"a", "x", "y", "b", "c"} // turn by turn; "a" taken once
	if !reflect.DeepEqual(got, want) {
		t.Errorf("RoundRobin = %q, want %q", got, want)
	}
}

func TestKept(t *testing.T) {
	qrs := []QueryResult{{Query: Query{"a", "need"}}, {Query: Query{"r", "rule"}}, {Query: Query{"q", "original"}}}
	kinds := func(qs []QueryResult) (out []string) {
		for _, q := range qs {
			out = append(out, q.Kind)
		}
		return out
	}
	for abl, want := range map[string][]string{
		"":          {"need", "rule", "original"},
		AblOriginal: {"need", "rule"},
		AblAnchors:  {"need", "original"},
	} {
		if got := kinds(Kept(abl, qrs)); !reflect.DeepEqual(got, want) {
			t.Errorf("Kept(%q) = %q, want %q", abl, got, want)
		}
	}
	only := []QueryResult{{Query: Query{"q", "original"}}} // fallback: the only query is kept
	if got := Kept(AblOriginal, only); len(got) != 1 {
		t.Errorf("Kept dropped the fallback's only query")
	}
}

func TestAssemblePooled(t *testing.T) {
	f := func(x float64) *float64 { return &x }
	qrs := []QueryResult{
		{Result: Result{Candidates: []Candidate{{Chunk: "a", Rerank: f(0.2)}, {Chunk: "b", Rerank: f(0.9)}, {Chunk: "z"}}}},
		{Result: Result{Candidates: []Candidate{{Chunk: "a", Rerank: f(0.95)}, {Chunk: "c", Rerank: f(0.9)}}}},
	}
	got := Assemble(AblRoundRobin, qrs)
	want := []string{"a", "b", "c"} // "a" at its best score; b and c tie, by chunk id; unreranked "z" left out
	if !reflect.DeepEqual(got, want) {
		t.Errorf("pooled = %q, want %q", got, want)
	}
}
