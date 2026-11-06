package systems

import (
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Anchor detection (ADR-0008 section 8): spans of a question that a search must not lose,
// found by generic surface features only.

var (
	quoteRes = []*regexp.Regexp{
		regexp.MustCompile(`"([^"\n]+)"`),
		regexp.MustCompile(`“([^”\n]+)”`),
		regexp.MustCompile(`‘([^’\n]+)’`),
		// A single quote counts only at a word boundary, so possessives aren't quotes.
		regexp.MustCompile(`(?:^|[^\pL\pN])'([^'\n]+?)'(?:[^\pL\pN]|$)`),
	}
	month   = `(?:January|February|March|April|May|June|July|August|September|October|November|December)`
	dateRes = []*regexp.Regexp{
		regexp.MustCompile(`\b` + month + `(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?\b`),
		regexp.MustCompile(`\b\d{4}-\d{2}-\d{2}\b`),
		regexp.MustCompile(`\b(?:19|20)\d{2}\b`),
	}
	wordRe     = regexp.MustCompile(`[\pL\pN][\pL\pN&'’\-]*`)
	connectors = map[string]bool{"of": true, "the": true, "for": true, "de": true, "del": true,
		"da": true, "di": true, "du": true, "la": true, "le": true, "van": true, "von": true}
)

type span struct{ start, end int }

func overlaps(s span, taken []span) bool {
	for _, t := range taken {
		if s.start < t.end && t.start < s.end {
			return true
		}
	}
	return false
}

// Anchors returns the question's anchors in question order, without repeats (ignoring case).
func Anchors(q string) []string {
	var spans []span
	add := func(s span) {
		if s.end > s.start && !overlaps(s, spans) {
			spans = append(spans, s)
		}
	}
	for _, re := range quoteRes { // 1. quoted spans (the capture group)
		for _, m := range re.FindAllStringSubmatchIndex(q, -1) {
			add(span{m[2], m[3]})
		}
	}
	for _, re := range dateRes { // 2. dates, longest forms first
		for _, m := range re.FindAllStringIndex(q, -1) {
			add(span{m[0], m[1]})
		}
	}
	for _, s := range names(q) { // 3. names
		add(s)
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	var out []string
	seen := map[string]bool{}
	for _, s := range spans {
		a := strings.TrimSpace(q[s.start:s.end])
		if k := strings.ToLower(a); a != "" && !seen[k] {
			seen[k] = true
			out = append(out, a)
		}
	}
	return out
}

// names finds runs of capitalised words (skipping the question's first word), joined only by
// whitespace, with connector words allowed between capitalised words.
func names(q string) []span {
	words := wordRe.FindAllStringIndex(q, -1)
	capital := func(w []int) bool {
		r, _ := utf8.DecodeRuneInString(q[w[0]:])
		return unicode.IsUpper(r)
	}
	var out []span
	for i := 1; i < len(words); { // words[0] is the question's first word
		if !capital(words[i]) {
			i++
			continue
		}
		last := i // index of the run's last capitalised word
		for j := i + 1; j < len(words) && possessive(q[words[last][0]:words[last][1]]) == 0; j++ {
			if strings.TrimSpace(q[words[j-1][1]:words[j][0]]) != "" {
				break // only whitespace may join words in a run
			}
			if capital(words[j]) {
				last = j
			} else if !connectors[q[words[j][0]:words[j][1]]] {
				break
			}
		}
		end := words[last][1]
		end -= possessive(q[words[last][0]:end]) // a possessive ends a name and is dropped
		out = append(out, span{words[i][0], end})
		i = last + 1
	}
	return out
}

// possessive returns the byte length of a trailing possessive ('s, ’s, or an apostrophe after s).
func possessive(w string) int {
	for _, p := range []string{"'s", "’s"} {
		if strings.HasSuffix(w, p) {
			return len(p)
		}
	}
	for _, p := range []string{"s'", "s’"} {
		if strings.HasSuffix(w, p) {
			return len(p) - 1
		}
	}
	return 0
}

// normAnchor reduces text to lower-case words separated by single spaces, padded so that
// containment matches whole words only: the covered test ignores case, punctuation and spacing.
func normAnchor(s string) string {
	f := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) })
	return " " + strings.Join(f, " ") + " "
}

// RuleNeed joins the anchors that no need contains (ADR-0008 section 8) into one keyword
// query, in question order; "" if every anchor is covered.
func RuleNeed(anchors, needs []string) string {
	var joined []string
	for _, n := range needs {
		joined = append(joined, normAnchor(n))
	}
	all := strings.Join(joined, "|")
	var missing []string
	for _, a := range anchors {
		if !strings.Contains(all, normAnchor(a)) {
			missing = append(missing, a)
		}
	}
	return strings.Join(missing, " ")
}

// Names reports whether text contains phrase as whole words, ignoring case, punctuation and
// spacing (the same test as an anchor's "covered"). An empty phrase is never named.
func Names(text, phrase string) bool {
	p := normAnchor(phrase)
	return strings.TrimSpace(p) != "" && strings.Contains(normAnchor(text), p)
}
