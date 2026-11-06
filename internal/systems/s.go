package systems

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sort"
	"strings"
)

// System S, the context layer (ADR-0008).

// SplitPromptVersion names the split prompt; changing the text needs a new version (ADR-0008 section 7).
const SplitPromptVersion = "split-v1"

// SplitPrompt asks the generator for the question's information needs (ADR-0008 section 1).
const SplitPrompt = `You prepare search queries for a retrieval system.
Split the user's question into the separate pieces of information needed to answer it, and write one short search query for each piece.
Rules:
- Write 1 to 4 queries. Use 1 if the question needs only one piece of information.
- Keep every name, source, title and date from the question in the query that needs it.
- Do not answer the question, and do not add facts that are not in the question.
Reply with JSON only, in this form: {"needs": ["first query", "second query"]}`

func SplitPromptHash() string {
	h := sha256.Sum256([]byte(SplitPrompt))
	return hex.EncodeToString(h[:])[:12]
}

// PlanRulesVersion names the rules that turn a split reply into queries (validation, anchors,
// rule need, order). It is part of S's config hash; bump it whenever those rules change.
const PlanRulesVersion = "plan-v2" // v2: "and" isn't a connector; covered ignores punctuation (ADR-0008 section 8)

// MaxNeeds caps the LLM's needs (ADR-0008 section 1).
const MaxNeeds = 4

// ParseNeeds validates the split reply: the first JSON object in it, its "needs" strings
// trimmed, empties and repeats (ignoring case) dropped, capped at MaxNeeds. ok is false when
// nothing usable came back, which triggers the fallback.
func ParseNeeds(reply string) (needs []string, ok bool) {
	i, j := strings.Index(reply, "{"), strings.LastIndex(reply, "}")
	if i < 0 || j < i {
		return nil, false
	}
	var v struct {
		Needs []string `json:"needs"`
	}
	if json.Unmarshal([]byte(reply[i:j+1]), &v) != nil {
		return nil, false
	}
	seen := map[string]bool{}
	for _, n := range v.Needs {
		n = strings.Join(strings.Fields(n), " ")
		if k := strings.ToLower(n); n != "" && !seen[k] && len(needs) < MaxNeeds {
			seen[k] = true
			needs = append(needs, n)
		}
	}
	return needs, len(needs) > 0
}

// Query is one search S runs for a question.
type Query struct {
	Text string `json:"text"`
	Kind string `json:"kind"` // "need" (from the LLM), "rule" (uncovered anchors) or "original"
}

// Plan is S's recorded split for one question, reused by every S variant (ADR-0008 section 7).
type Plan struct {
	Anchors  []string `json:"anchors"`
	Needs    []string `json:"needs"`
	Fallback bool     `json:"fallback"` // the reply was unusable: only the original question is searched
	Queries  []Query  `json:"queries"`  // in round-robin order: needs, rule need, original question last
}

// BuildPlan turns the split reply into S's queries (ADR-0008 sections 1, 3 and 8).
func BuildPlan(question, reply string) Plan {
	p := Plan{Anchors: Anchors(question)}
	needs, ok := ParseNeeds(reply)
	if !ok {
		p.Fallback = true
		p.Queries = []Query{{question, "original"}}
		return p
	}
	p.Needs = needs
	seen := map[string]bool{strings.ToLower(question): true}
	var kept []string // needs searched as needs; only these cover anchors
	for _, n := range needs {
		if !seen[strings.ToLower(n)] {
			seen[strings.ToLower(n)] = true
			kept = append(kept, n)
			p.Queries = append(p.Queries, Query{n, "need"})
		}
	}
	if r := RuleNeed(p.Anchors, kept); r != "" && !seen[strings.ToLower(r)] {
		p.Queries = append(p.Queries, Query{r, "rule"})
	}
	p.Queries = append(p.Queries, Query{question, "original"})
	return p
}

// RoundRobin interleaves ranked lists: each list's best in turn, then each one's second best,
// and so on, skipping chunks already taken (ADR-0008 section 3). Fitting the budget is left to
// answer.Build, which skips what doesn't fit and continues, as for B3.
func RoundRobin(lists [][]string) []string {
	var out []string
	seen := map[string]bool{}
	for i := 0; ; i++ {
		more := false
		for _, l := range lists {
			if i < len(l) {
				more = true
				if !seen[l[i]] {
					seen[l[i]] = true
					out = append(out, l[i])
				}
			}
		}
		if !more {
			return out
		}
	}
}

// QueryResult is one of S's searches for a question and what it returned.
type QueryResult struct {
	Query
	Result
}

// Ablations of S, each removing exactly one part (ADR-0008 section 7). The system id of an
// ablation run is "S-" + its name.
const (
	AblPerNeedScoring = "per-need-scoring"  // each query's candidates reranked against the whole question
	AblRoundRobin     = "round-robin"       // all reranked candidates pooled and sorted by reranker score
	AblOriginal       = "original-question" // the original-question query dropped
	AblAnchors        = "anchor-check"      // the rule need dropped
)

// Ablations lists the valid ablation names.
var Ablations = []string{AblPerNeedScoring, AblRoundRobin, AblOriginal, AblAnchors}

// Reassembled reports whether an ablation only re-assembles S's recorded per-query lists
// (no new searches or reranking).
func Reassembled(ablation string) bool {
	return ablation == AblRoundRobin || ablation == AblOriginal || ablation == AblAnchors
}

// Kept returns the searches an S variant assembles from: all of them, or all but the
// original-question query or the rule need for those ablations. A query that is the plan's
// only one (the fallback) is always kept, since nothing would remain without it.
func Kept(ablation string, qrs []QueryResult) []QueryResult {
	drop := map[string]string{AblOriginal: "original", AblAnchors: "rule"}[ablation]
	if drop == "" || len(qrs) == 1 {
		return qrs
	}
	var out []QueryResult
	for _, q := range qrs {
		if q.Kind != drop {
			out = append(out, q)
		}
	}
	return out
}

// Assemble orders the chunks S offers to answer.Build: round-robin over the per-query lists
// (section 3), or, for the S - round-robin ablation, every reranked candidate pooled by
// reranker score, ties by chunk id, each chunk once at its best score.
func Assemble(ablation string, qrs []QueryResult) []string {
	if ablation != AblRoundRobin {
		lists := make([][]string, len(qrs))
		for i, q := range qrs {
			lists[i] = q.Ranked
		}
		return RoundRobin(lists)
	}
	best := map[string]float64{}
	for _, q := range qrs {
		for _, c := range q.Candidates {
			if c.Rerank != nil {
				if s, ok := best[c.Chunk]; !ok || *c.Rerank > s {
					best[c.Chunk] = *c.Rerank
				}
			}
		}
	}
	out := make([]string, 0, len(best))
	for id := range best {
		out = append(out, id)
	}
	sort.Slice(out, func(i, j int) bool {
		if best[out[i]] != best[out[j]] {
			return best[out[i]] > best[out[j]]
		}
		return out[i] < out[j]
	})
	return out
}
