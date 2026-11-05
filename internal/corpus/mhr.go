package corpus

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

type mhrArticle struct {
	Title       string `json:"title"`
	Source      string `json:"source"`
	PublishedAt string `json:"published_at"`
	URL         string `json:"url"`
	Body        string `json:"body"`
}

type mhrQuery struct {
	Query        string `json:"query"`
	Answer       string `json:"answer"`
	QuestionType string `json:"question_type"`
	EvidenceList []struct {
		URL  string `json:"url"`
		Fact string `json:"fact"`
	} `json:"evidence_list"`
}

// LoadMHR loads MultiHop-RAG: one article = one document (ADR-0002 section 1).
// Question ids are content hashes of the query text, which is unique in the pinned file.
func LoadMHR(corpusPath, queriesPath string) (*Set, error) {
	var arts []mhrArticle
	if err := readJSON(corpusPath, &arts); err != nil {
		return nil, err
	}
	set := &Set{Docs: make(map[string]*Document, len(arts))}
	byURL := make(map[string]*Document, len(arts))
	for _, a := range arts {
		d := &Document{
			ID: hashID("mhr-", a.URL), Title: a.Title, Source: a.Source,
			Date: dateOnly(a.PublishedAt), URL: a.URL, Text: a.Body,
		}
		if err := addDoc(set.Docs, d, a.URL); err != nil {
			return nil, err
		}
		byURL[a.URL] = d
	}

	var qs []mhrQuery
	if err := readJSON(queriesPath, &qs); err != nil {
		return nil, err
	}
	idx := make(map[string]normIndex)
	seen := make(map[string]bool, len(qs))
	for _, r := range qs {
		q := &Question{
			ID: hashID("mhr-q-", r.Query), Bench: "mhr", Text: r.Query,
			Type: strings.TrimSuffix(r.QuestionType, "_query"), Answers: []string{r.Answer},
		}
		if seen[q.ID] {
			return nil, fmt.Errorf("duplicate question id %s", q.ID)
		}
		seen[q.ID] = true
		docSet := map[string]bool{}
		for _, e := range r.EvidenceList {
			d, ok := byURL[e.URL]
			if !ok {
				return nil, fmt.Errorf("%s: evidence url not in corpus: %s", q.ID, e.URL)
			}
			ni, ok := idx[d.ID]
			if !ok {
				ni = newNormIndex(d.Text)
				idx[d.ID] = ni
			}
			s, t, ok := ni.find(e.Fact)
			if !ok {
				return nil, fmt.Errorf("%s: gold fact not found in %s", q.ID, d.ID)
			}
			q.Gold = append(q.Gold, Span{DocID: d.ID, Start: s, End: t})
			docSet[d.ID] = true
		}
		q.Titles = len(docSet)
		if q.Titles == 0 {
			q.Group = "null:" + q.ID // null queries have no evidence; each is its own group
		} else {
			ids := make([]string, 0, len(docSet))
			for id := range docSet {
				ids = append(ids, id)
			}
			sort.Strings(ids)
			q.Group = strings.Join(ids, "|")
		}
		set.Questions = append(set.Questions, q)
	}
	return set, nil
}

func dateOnly(ts string) string {
	if len(ts) >= 10 {
		return ts[:10]
	}
	return ts
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}
