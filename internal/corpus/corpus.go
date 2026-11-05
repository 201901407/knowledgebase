// Package corpus loads benchmark documents and questions into the ADR-0002 data model.
package corpus

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"
)

// Document is one source document. Text is stored unmodified (ADR-0002 section 1).
type Document struct {
	ID     string
	Title  string
	Source string // MultiHop-RAG only
	Date   string // MultiHop-RAG only, YYYY-MM-DD
	URL    string // MultiHop-RAG only
	Text   string
}

// Header is the contextual header shown with every chunk (ADR-0002 section 4).
func (d *Document) Header() string {
	if d.Source == "" {
		return d.Title
	}
	return d.Title + " · " + d.Source + " · " + d.Date
}

// Span is an in-memory byte span [Start, End) into a document's original text. Spans
// written to disk are converted to code-point offsets (answer.Loc, ADR-0002 section 3).
type Span struct {
	DocID string `json:"doc_id"`
	Start int    `json:"start"`
	End   int    `json:"end"`
}

// Question is one benchmark question with its gold labels.
type Question struct {
	ID      string
	Bench   string // "mhr" or "musique"
	Text    string
	Type    string   // MultiHop-RAG question type, or MuSiQue hop type
	Answers []string // gold answer first, then aliases
	Gold    []Span   // gold evidence spans; empty for null queries
	Group   string   // MultiHop-RAG evidence-set group, or MuSiQue final sub-question id
	Titles  int      // distinct gold documents
}

// Set holds the documents and questions of one benchmark split.
type Set struct {
	Docs      map[string]*Document
	Questions []*Question
	byID      map[string]*Question
}

// Question returns the question with the given id, or nil.
func (s *Set) Question(id string) *Question {
	if s.byID == nil {
		s.byID = make(map[string]*Question, len(s.Questions))
		for _, q := range s.Questions {
			s.byID[q.ID] = q
		}
	}
	return s.byID[id]
}

func hashID(prefix, key string) string {
	h := sha256.Sum256([]byte(key))
	return prefix + hex.EncodeToString(h[:])[:10]
}

func addDoc(docs map[string]*Document, d *Document, key string) error {
	if prev, ok := docs[d.ID]; ok {
		return fmt.Errorf("document id collision %s: %q vs %q", d.ID, key, prev.Title)
	}
	docs[d.ID] = d
	return nil
}

// normIndex maps a whitespace-collapsed copy of text back to original offsets.
type normIndex struct {
	norm string
	orig []int // orig[i] = offset in the original text of norm byte i
}

func newNormIndex(text string) normIndex {
	var b strings.Builder
	orig := make([]int, 0, len(text))
	prevSpace := false
	for i := 0; i < len(text); i++ {
		c := text[i]
		if c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v' {
			if prevSpace {
				continue
			}
			b.WriteByte(' ')
			orig = append(orig, i)
			prevSpace = true
			continue
		}
		b.WriteByte(c)
		orig = append(orig, i)
		prevSpace = false
	}
	return normIndex{norm: b.String(), orig: orig}
}

// find locates s (whitespace-normalised) and returns its original span.
func (n normIndex) find(s string) (int, int, bool) {
	f := strings.Join(strings.Fields(s), " ")
	if f == "" {
		return 0, 0, false
	}
	p := strings.Index(n.norm, f)
	if p < 0 {
		return 0, 0, false
	}
	return n.orig[p], n.orig[p+len(f)-1] + 1, true
}
