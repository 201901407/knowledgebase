// Package judge checks whether each shown claim's citations support it (ADR-0003 section 3.4).
package judge

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
)

// PromptVersion names the judge prompt and schema; changing either needs a new version.
const PromptVersion = "judge-v1"

const SystemPrompt = `You check whether cited evidence supports claims.

Each claim comes with the sentences it cites. Each cited sentence is shown with its source line (title · source · date) and the passage around it.

For each claim decide:
- supported: "yes" if the cited sentences, together with their source lines, support everything the claim states. A comparison or an order in time that follows directly from them counts as supported. "no" if any part of the claim is not supported by them.
- for each cited sentence, relevant: "yes" if it supports at least part of the claim, otherwise "no".

Judge only on the cited sentences and their source lines. Use the passage only to work out what words like "he" or "the company" refer to. Do not use outside knowledge.

Reply with JSON only, covering every claim and every citation, in this form:
{"claims": [{"id": "C1", "supported": "yes", "citations": [{"h": "S4", "relevant": "yes"}]}]}`

func PromptHash() string {
	h := sha256.Sum256([]byte(SystemPrompt + string(schemaJSON)))
	return hex.EncodeToString(h[:])[:12]
}

// Cited is one cited sentence as the judge sees it.
type Cited struct {
	H, Header, Sentence, Passage string
}

// Claim is one shown sentence to judge, its text without handles.
type Claim struct {
	ID    string
	Text  string
	Cited []Cited // one per distinct handle, in citation order
}

// UserMessage lists the claims and their cited sentences.
func UserMessage(cs []Claim) string {
	var b strings.Builder
	for _, c := range cs {
		fmt.Fprintf(&b, "Claim %s: %s\nCited:\n", c.ID, c.Text)
		for _, s := range c.Cited {
			fmt.Fprintf(&b, "[%s] Source: %s\n     Sentence: %s\n     Passage: %s\n", s.H, s.Header, s.Sentence, s.Passage)
		}
		b.WriteString("\n")
	}
	return b.String()
}

var schemaJSON = []byte(`{"type":"object","properties":{"claims":{"type":"array","items":{"type":"object","properties":{` +
	`"id":{"type":"string"},"supported":{"type":"string","enum":["yes","no"]},"citations":{"type":"array","items":` +
	`{"type":"object","properties":{"h":{"type":"string"},"relevant":{"type":"string","enum":["yes","no"]}},` +
	`"required":["h","relevant"]}}},"required":["id","supported","citations"]}}},"required":["claims"]}`)

// ResponseFormat is the JSON schema the reply must match (OpenAI-compatible response_format), in
// the provider's default best-effort mode: strict mode was measured to be rejected far more often
// (ADR-0003 section 3.4).
func ResponseFormat() any {
	return map[string]any{"type": "json_schema", "json_schema": map[string]any{
		"name": "verdicts", "schema": json.RawMessage(schemaJSON)}}
}

// Verdict is the judge's decision on one claim: supported, and for each cited handle in the
// claim's order, relevant.
type Verdict struct {
	Supported bool   `json:"supported"`
	Relevant  []bool `json:"relevant"`
}

// Parse reads the reply. ok is false unless it decides every claim and every citation of each,
// with "yes" or "no"; such a reply is retried, never recorded (ADR-0003 section 3.4).
func Parse(reply string, cs []Claim) (vs []Verdict, ok bool) {
	i, j := strings.Index(reply, "{"), strings.LastIndex(reply, "}")
	if i < 0 || j < i {
		return nil, false
	}
	var r struct {
		Claims []struct {
			ID        string `json:"id"`
			Supported string `json:"supported"`
			Citations []struct {
				H        string `json:"h"`
				Relevant string `json:"relevant"`
			} `json:"citations"`
		} `json:"claims"`
	}
	if json.Unmarshal([]byte(reply[i:j+1]), &r) != nil {
		return nil, false
	}
	yes := map[string]bool{"yes": true, "no": false}
	byID := map[string]int{}
	for k, c := range r.Claims {
		byID[strings.TrimSpace(c.ID)] = k
	}
	for _, c := range cs {
		k, found := byID[c.ID]
		if !found {
			return nil, false
		}
		got := r.Claims[k]
		sup, valid := yes[strings.ToLower(strings.TrimSpace(got.Supported))]
		if !valid {
			return nil, false
		}
		rel := map[string]bool{}
		for _, ct := range got.Citations {
			v, valid := yes[strings.ToLower(strings.TrimSpace(ct.Relevant))]
			if !valid {
				return nil, false
			}
			rel[strings.Trim(strings.TrimSpace(ct.H), "[]")] = v
		}
		v := Verdict{Supported: sup}
		for _, s := range c.Cited {
			r, found := rel[s.H]
			if !found {
				return nil, false
			}
			v.Relevant = append(v.Relevant, r)
		}
		vs = append(vs, v)
	}
	return vs, true
}
