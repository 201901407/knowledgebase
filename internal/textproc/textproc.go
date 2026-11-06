// Package textproc implements the ADR-0002 chunking rules with the ADR-0005 tokenizer.
package textproc

import (
	"fmt"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	tiktoken "github.com/pkoukk/tiktoken-go"
	loader "github.com/pkoukk/tiktoken-go-loader"
)

// Tokenizer is the fixed tokenizer for every size and budget count (ADR-0005 section 1.3).
const Tokenizer = "o200k_base"

var (
	encOnce sync.Once
	enc     *tiktoken.Tiktoken
)

// Count returns the number of o200k_base tokens in s. Special-token strings count as text.
func Count(s string) int {
	encOnce.Do(func() {
		tiktoken.SetBpeLoader(loader.NewOfflineLoader()) // BPE files embedded: no download
		e, err := tiktoken.GetEncoding(Tokenizer)
		if err != nil {
			panic(err)
		}
		enc = e
	})
	return len(enc.EncodeOrdinary(s))
}

// Range is a character span [Start, End) into a document's text.
type Range struct{ Start, End int }

// trim shrinks [a, b) to exclude leading and trailing whitespace.
func trim(text string, a, b int) (int, int) {
	for a < b && isSpace(text[a]) {
		a++
	}
	for b > a && isSpace(text[b-1]) {
		b--
	}
	return a, b
}

func isSpace(c byte) bool {
	return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '\f' || c == '\v'
}

// Paragraphs returns the non-empty blank-line-separated paragraphs of text, trimmed.
func Paragraphs(text string) []Range {
	var out []Range
	pos := 0
	for {
		i := strings.Index(text[pos:], "\n\n")
		end := len(text)
		if i >= 0 {
			end = pos + i
		}
		if a, b := trim(text, pos, end); a < b {
			out = append(out, Range{a, b})
		}
		if i < 0 {
			return out
		}
		pos = end + 2
	}
}

// Abbreviations that end in a full stop without ending a sentence.
var abbrev = map[string]bool{
	"mr": true, "mrs": true, "ms": true, "dr": true, "prof": true, "sr": true, "jr": true, "st": true,
	"vs": true, "etc": true, "inc": true, "ltd": true, "co": true, "corp": true, "no": true, "gen": true,
	"gov": true, "sen": true, "rep": true, "rev": true, "lt": true, "col": true, "capt": true, "sgt": true,
	"jan": true, "feb": true, "mar": true, "apr": true, "jun": true, "jul": true, "aug": true, "sep": true,
	"sept": true, "oct": true, "nov": true, "dec": true, "e.g": true, "i.e": true, "u.s": true, "u.k": true,
	"u.n": true, "a.m": true, "p.m": true, "approx": true, "est": true, "fig": true, "vol": true,
}

// Sentences splits text[start:end) into sentences with a deterministic rule-based segmenter
// (ADR-0002 section 3). A line break always ends a sentence; '.', '!' or '?' ends one when
// followed by whitespace and an upper-case letter, digit, quote or bracket, unless the word
// before a '.' is a known abbreviation or a single letter (an initial).
func Sentences(text string, start, end int) []Range {
	var out []Range
	emit := func(a, b int) {
		if a, b = trim(text, a, b); a < b {
			out = append(out, Range{a, b})
		}
	}
	s := start
	for i := start; i < end; i++ {
		c := text[i]
		if c == '\n' {
			emit(s, i)
			s = i + 1
			continue
		}
		if c != '.' && c != '!' && c != '?' {
			continue
		}
		j := i + 1
		for j < end { // closing quotes and brackets stay with the sentence
			r, w := utf8.DecodeRuneInString(text[j:end])
			if !strings.ContainsRune("\"')]”’", r) {
				break
			}
			j += w
		}
		if j >= end || !isSpace(text[j]) {
			continue
		}
		k := j
		for k < end && isSpace(text[k]) && text[k] != '\n' {
			k++
		}
		if k >= end {
			continue
		}
		r, _ := utf8.DecodeRuneInString(text[k:])
		if !(unicode.IsUpper(r) || unicode.IsDigit(r) || strings.ContainsRune("\"'([“‘", r)) {
			continue
		}
		if c == '.' && isAbbrev(text, s, i) {
			continue
		}
		emit(s, j)
		s = j
		i = j - 1
	}
	emit(s, end)
	return out
}

func isAbbrev(text string, sentStart, dot int) bool {
	w := dot
	for w > sentStart && !isSpace(text[w-1]) && text[w-1] != '(' && text[w-1] != '"' {
		w--
	}
	word := strings.ToLower(text[w:dot])
	if word == "" {
		return false
	}
	if utf8.RuneCountInString(word) == 1 {
		r, _ := utf8.DecodeRuneInString(word)
		return unicode.IsLetter(r)
	}
	return abbrev[word]
}

// Chunk is a character span of one document plus its sentence spans (ADR-0002 section 3).
type Chunk struct {
	DocID     string
	Ord       int
	Start     int
	End       int
	Tokens    int
	Sentences []Range
}

// ChunkDoc packs whole paragraphs into chunks of at most target tokens. A paragraph over the
// target is split at sentence boundaries; a single sentence over the target stays whole.
// Chunks never cross documents and never overlap (ADR-0002 section 2).
func ChunkDoc(docID, text string, target int) []Chunk {
	var units []Range
	for _, p := range Paragraphs(text) {
		if Count(text[p.Start:p.End]) <= target {
			units = append(units, p)
			continue
		}
		units = append(units, pack(text, Sentences(text, p.Start, p.End), target)...)
	}
	var out []Chunk
	for i, r := range pack(text, units, target) {
		out = append(out, Chunk{
			DocID: docID, Ord: i, Start: r.Start, End: r.End,
			Tokens: Count(text[r.Start:r.End]), Sentences: Sentences(text, r.Start, r.End),
		})
	}
	return out
}

// pack greedily merges consecutive ranges while the merged span stays within target tokens.
func pack(text string, rs []Range, target int) []Range {
	var out []Range
	for _, r := range rs {
		if n := len(out); n > 0 && Count(text[out[n-1].Start:r.End]) <= target {
			out[n-1].End = r.End
			continue
		}
		out = append(out, r)
	}
	return out
}

// ChunkID is a chunk's id everywhere it is recorded: "<doc_id>#<ord>".
func ChunkID(docID string, ord int) string {
	return fmt.Sprintf("%s#%d", docID, ord)
}
