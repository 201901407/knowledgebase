// Package answer renders evidence with sentence handles, holds the shared answer-and-citation
// prompt (ADR-0003 section 2.3), parses model output, and resolves cited handles to spans
// (ADR-0002 section 3).
package answer

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"

	"kb/internal/metrics"
	"kb/internal/textproc"
)

// PromptVersion changes whenever SystemPrompt or the context format changes.
const PromptVersion = "answer-v2" // v2: context format v2; prompt text unchanged (v3, v4 rejected: ADR-0003 section 3.6)

// ContextFormat names how Build counts and lays out evidence; every retrieve config records it
// (ADR-0007 section 4).
const ContextFormat = "context-v2: each document's header shown and counted once, its chunks in text order"

// Abstain is the exact short answer for "the evidence doesn't answer this".
const Abstain = "Insufficient information."

const SystemPrompt = `You answer questions using only the evidence provided.

The evidence is a set of passages. Each passage starts with a line naming its source, followed by numbered sentences such as [S3].

Reply in exactly this format and nothing else:
ANSWER: <short answer>
EXPLANATION: <1 to 4 sentences that justify the answer>

Rules:
1. Use only the evidence. Do not use outside knowledge.
2. Keep the short answer as brief as possible: a name, a number, a date, a few words, or Yes / No for a yes-or-no question.
3. In the explanation, end every sentence with the handles of the evidence sentences that support it, placed before the full stop, for example: "The company was founded in 1998 [S4]." A sentence may cite several handles, for example [S2][S7].
4. Cite only handles that appear in the evidence.
5. If the evidence does not contain enough information to answer, reply exactly:
ANSWER: ` + Abstain + `
EXPLANATION: ` + AbstainExplanation

// ClosedPromptVersion names B0's closed-book prompt: the same reply format, short-answer and
// abstention rules, but no evidence and no citations (ADR-0003 section 2.1).
const ClosedPromptVersion = "answer-closed-v1"

const ClosedSystemPrompt = `You answer questions from your own knowledge. No evidence is provided.

Reply in exactly this format and nothing else:
ANSWER: <short answer>
EXPLANATION: <1 to 4 sentences that justify the answer>

Rules:
1. Keep the short answer as brief as possible: a name, a number, a date, a few words, or Yes / No for a yes-or-no question.
2. If you do not know enough to answer, reply exactly:
ANSWER: ` + Abstain + `
EXPLANATION: I do not know enough to answer.`

// ClosedPromptHash identifies the exact closed-book prompt text in run configs.
func ClosedPromptHash() string {
	h := sha256.Sum256([]byte(ClosedSystemPrompt))
	return hex.EncodeToString(h[:])[:12]
}

// PromptHash identifies the exact prompt text in run configs.
func PromptHash() string {
	h := sha256.Sum256([]byte(SystemPrompt))
	return hex.EncodeToString(h[:])[:12]
}

// Passage is one chunk to show the model, with its document's header and text.
type Passage struct {
	Header  string
	DocText string
	Chunk   textproc.Chunk
}

// Loc is a recorded location: a span of a document's original text in Unicode code-point
// offsets, end exclusive, so text[start:end] works in any language (ADR-0002 section 3).
// In memory, Go works in byte offsets; every span written to disk is converted to a Loc.
type Loc struct {
	DocID string `json:"doc_id"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

// LocOf converts a byte span of text into code-point offsets.
func LocOf(docID, text string, byteStart, byteEnd int) Loc {
	s := utf8.RuneCountInString(text[:byteStart])
	return Loc{DocID: docID, Start: s, End: s + utf8.RuneCountInString(text[byteStart:byteEnd])}
}

// Handle maps a sentence handle shown to the model to its location in the original document.
type Handle struct {
	H string `json:"h"`
	Loc
}

// Context is the assembled evidence for one question.
type Context struct {
	Body           string   `json:"-"`
	Handles        []Handle `json:"handles"`
	ChunkIDs       []string `json:"chunks"`
	EvidenceTokens int      `json:"evidence_tokens"` // headers + chunk text, as counted against the budget
	Truncated      bool     `json:"truncated"`       // a passage was dropped to stay within the budget
}

// Build takes passages in the given order, skipping any that doesn't fit and continuing, until
// the evidence budget is reached. A passage costs its chunk's tokens, plus its document's header
// when it is the first passage taken from that document. Each document is shown once: its
// header, then its taken chunks in text order; documents in the order first taken (ADR-0007
// section 4). ChunkIDs keep the order taken.
func Build(ps []Passage, budget int) Context {
	type doc struct {
		p      Passage // the first taken: header and document text
		chunks []textproc.Chunk
	}
	var c Context
	var docs []*doc
	byID := map[string]*doc{}
	for _, p := range ps {
		d := byID[p.Chunk.DocID]
		cost := p.Chunk.Tokens
		if d == nil {
			cost += textproc.Count(p.Header)
		}
		if c.EvidenceTokens+cost > budget {
			c.Truncated = true
			continue
		}
		c.EvidenceTokens += cost
		c.ChunkIDs = append(c.ChunkIDs, textproc.ChunkID(p.Chunk.DocID, p.Chunk.Ord))
		if d == nil {
			d = &doc{p: p}
			byID[p.Chunk.DocID] = d
			docs = append(docs, d)
		}
		d.chunks = append(d.chunks, p.Chunk)
	}
	var b strings.Builder
	n := 0
	for _, d := range docs {
		sort.Slice(d.chunks, func(i, j int) bool { return d.chunks[i].Ord < d.chunks[j].Ord })
		fmt.Fprintf(&b, "Source: %s\n", d.p.Header)
		for _, ch := range d.chunks {
			for _, s := range ch.Sentences {
				n++
				h := fmt.Sprintf("S%d", n)
				c.Handles = append(c.Handles, Handle{H: h, Loc: LocOf(ch.DocID, d.p.DocText, s.Start, s.End)})
				fmt.Fprintf(&b, "[%s] %s\n", h, d.p.DocText[s.Start:s.End])
			}
		}
		b.WriteString("\n")
	}
	c.Body = b.String()
	return c
}

// UserMessage is the user turn: evidence first, then the question.
func UserMessage(c Context, question string) string {
	return "Evidence:\n\n" + c.Body + "Question: " + question
}

var (
	outRe    = regexp.MustCompile(`(?is)^\s*\**\s*ANSWER\s*:?\s*\**\s*(.*?)\s*\**\s*EXPLANATION\s*:?\s*\**\s*(.*?)\s*$`)
	handleRe = regexp.MustCompile(`\[(S\d+(?:\s*,\s*S\d+)*)\]`)
	onlyRefs = regexp.MustCompile(`^[\s\[\]S\d,.;:]*$`)
	leadRefs = regexp.MustCompile(`^(\s*\[S\d+(?:\s*,\s*S\d+)*\][.;,]?)+`)
)

// Output is a parsed model reply.
type Output struct {
	Parsed      bool   `json:"parsed"`
	Answer      string `json:"answer"`
	Explanation string `json:"explanation"`
}

// Parse extracts the short answer and explanation. Parsed is false if the format wasn't followed.
func Parse(content string) Output {
	m := outRe.FindStringSubmatch(content)
	if m == nil {
		return Output{}
	}
	return Output{Parsed: true, Answer: strings.TrimSpace(m[1]), Explanation: strings.TrimSpace(m[2])}
}

// Citation is one cited handle and the location it resolves to.
type Citation struct {
	H     string `json:"h"`
	Valid bool   `json:"valid"` // the handle was in this question's context
	Loc
}

// Claim is one explanation sentence and its citations.
type Claim struct {
	Text      string     `json:"text"`
	Citations []Citation `json:"citations"`
}

// Claims splits the explanation into sentences and resolves each sentence's handles.
// Fragments that contain only handles (e.g. "[S2]." after the full stop) join the
// previous sentence.
func Claims(expl string, c Context) []Claim {
	byH := make(map[string]Loc, len(c.Handles))
	for _, h := range c.Handles {
		byH[h.H] = h.Loc
	}
	var texts []string
	for _, r := range textproc.Sentences(expl, 0, len(expl)) {
		s := expl[r.Start:r.End]
		if n := len(texts); n > 0 {
			if onlyRefs.MatchString(s) {
				texts[n-1] += " " + s
				continue
			}
			if lead := leadRefs.FindString(s); lead != "" { // "B. [S9] C …": [S9] belongs to B
				texts[n-1] += " " + strings.TrimSpace(lead)
				s = strings.TrimSpace(s[len(lead):])
			}
		}
		texts = append(texts, s)
	}
	var out []Claim
	for _, t := range texts {
		cl := Claim{Text: t}
		for _, m := range handleRe.FindAllStringSubmatch(t, -1) {
			for _, h := range strings.Split(m[1], ",") {
				h = strings.TrimSpace(h)
				sp, ok := byH[h]
				cl.Citations = append(cl.Citations, Citation{H: h, Valid: ok, Loc: sp})
			}
		}
		out = append(out, cl)
	}
	return out
}

// AbstainExplanation is the explanation the prompt prescribes for an abstention.
const AbstainExplanation = "The evidence does not answer the question."

// IsAbstention reports whether a short answer is the abstention text, after normalisation.
func IsAbstention(short string) bool {
	return metrics.NormMHR(short) == metrics.NormMHR(Abstain)
}

// Shown applies the output gate (ADR-0003 section 3.6). It keeps only the explanation sentences
// with at least one valid citation, each with only its valid citations. An answer left with no
// such sentence, an unparsed reply among them, is shown as the abstention. An abstention is
// shown as it is. removed counts the sentences dropped.
func Shown(o Output, claims []Claim) (shown Output, kept []Claim, removed int) {
	if o.Parsed && IsAbstention(o.Answer) {
		return o, claims, 0
	}
	for _, c := range claims {
		var valid []Citation
		for _, ct := range c.Citations {
			if ct.Valid {
				valid = append(valid, ct)
			}
		}
		if len(valid) == 0 {
			removed++
			continue
		}
		kept = append(kept, Claim{Text: c.Text, Citations: valid})
	}
	if len(kept) == 0 {
		return Output{Parsed: true, Answer: Abstain, Explanation: AbstainExplanation}, nil, removed
	}
	return o, kept, removed
}

var spaceBeforePunct = regexp.MustCompile(`\s+([.,;:!?])`)

// StripHandles removes citation handles from a sentence, e.g. for the judge (ADR-0003 section 3.4).
func StripHandles(s string) string {
	s = handleRe.ReplaceAllString(s, "")
	return strings.TrimSpace(spaceBeforePunct.ReplaceAllString(strings.Join(strings.Fields(s), " "), "$1"))
}
