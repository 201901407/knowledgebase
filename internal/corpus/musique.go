package corpus

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type msqRow struct {
	ID                    string   `json:"id"`
	Question              string   `json:"question"`
	Answer                string   `json:"answer"`
	AnswerAliases         []string `json:"answer_aliases"`
	Answerable            bool     `json:"answerable"`
	QuestionDecomposition []struct {
		ID int `json:"id"`
	} `json:"question_decomposition"`
	Paragraphs []struct {
		Title         string `json:"title"`
		ParagraphText string `json:"paragraph_text"`
		IsSupporting  bool   `json:"is_supporting"`
	} `json:"paragraphs"`
}

// LoadMuSiQue loads one MuSiQue-Ans file (ADR-0002 section 1). Each Wikipedia title is
// one document: its unique paragraphs joined by a blank line, in order of first
// appearance in the file. The tuning split pools the train file by the same rule.
func LoadMuSiQue(path string) (*Set, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var rows []msqRow
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		var r msqRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		if r.Answerable {
			rows = append(rows, r)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}

	// Pool paragraphs by title in first-appearance order.
	type para struct {
		text  string
		start int
	}
	order := []string{}
	pool := map[string][]para{}
	seenPara := map[string]map[string]bool{}
	for _, r := range rows {
		for _, p := range r.Paragraphs {
			if _, ok := pool[p.Title]; !ok {
				order = append(order, p.Title)
				pool[p.Title] = nil
				seenPara[p.Title] = map[string]bool{}
			}
			if !seenPara[p.Title][p.ParagraphText] {
				seenPara[p.Title][p.ParagraphText] = true
				pool[p.Title] = append(pool[p.Title], para{text: p.ParagraphText})
			}
		}
	}
	set := &Set{Docs: make(map[string]*Document, len(order))}
	spans := map[string]map[string]Span{} // title -> paragraph text -> span
	for _, t := range order {
		var b strings.Builder
		spans[t] = map[string]Span{}
		id := hashID("msq-", t)
		for i, p := range pool[t] {
			if i > 0 {
				b.WriteString("\n\n")
			}
			s := b.Len()
			b.WriteString(p.text)
			spans[t][p.text] = Span{DocID: id, Start: s, End: b.Len()}
		}
		if err := addDoc(set.Docs, &Document{ID: id, Title: t, Text: b.String()}, t); err != nil {
			return nil, err
		}
	}

	for _, r := range rows {
		q := &Question{
			ID: r.ID, Bench: "musique", Text: r.Question,
			Type:    strings.SplitN(r.ID, "__", 2)[0],
			Answers: append([]string{r.Answer}, r.AnswerAliases...),
		}
		titles := map[string]bool{}
		for _, p := range r.Paragraphs {
			if p.IsSupporting {
				q.Gold = append(q.Gold, spans[p.Title][p.ParagraphText])
				titles[p.Title] = true
			}
		}
		q.Titles = len(titles)
		if n := len(r.QuestionDecomposition); n > 0 {
			q.Group = fmt.Sprint(r.QuestionDecomposition[n-1].ID)
		}
		set.Questions = append(set.Questions, q)
	}
	return set, nil
}
