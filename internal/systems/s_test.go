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
