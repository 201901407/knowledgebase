package judge

import "testing"

func TestParse(t *testing.T) {
	cs := []Claim{{ID: "C1", Cited: []Cited{{H: "S4"}, {H: "S9"}}}, {ID: "C2", Cited: []Cited{{H: "S2"}}}}
	good := `{"claims":[{"id":"C2","supported":"no","citations":[{"h":"[S2]","relevant":"no"}]},
		{"id":"C1","supported":"Yes","citations":[{"h":"S9","relevant":"no"},{"h":"S4","relevant":"yes"}]}]}`
	vs, ok := Parse(good, cs)
	if !ok || !vs[0].Supported || !vs[0].Relevant[0] || vs[0].Relevant[1] || vs[1].Supported || vs[1].Relevant[0] {
		t.Errorf("got %+v ok=%v", vs, ok)
	}
	for name, bad := range map[string]string{
		"claim missing":    `{"claims":[{"id":"C1","supported":"yes","citations":[{"h":"S4","relevant":"yes"},{"h":"S9","relevant":"no"}]}]}`,
		"citation missing": `{"claims":[{"id":"C1","supported":"yes","citations":[{"h":"S4","relevant":"yes"}]},{"id":"C2","supported":"no","citations":[{"h":"S2","relevant":"no"}]}]}`,
		"not yes or no":    `{"claims":[{"id":"C1","supported":"partly","citations":[{"h":"S4","relevant":"yes"},{"h":"S9","relevant":"no"}]},{"id":"C2","supported":"no","citations":[{"h":"S2","relevant":"no"}]}]}`,
		"not json":         `Claim C1 is supported.`,
	} {
		if _, ok := Parse(bad, cs); ok {
			t.Errorf("%s: should not parse", name)
		}
	}
}
