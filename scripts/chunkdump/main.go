// Command chunkdump writes every searchable chunk text (header + "\n" + chunk text, ADR-0002
// section 4) produced by the real chunker, for the model-input measurements in ADR-0006.
// Read-only over the datasets. Usage:
//
//	go run ./scripts/chunkdump -targets 128,256,320,384,448,512 -out chunks.jsonl
//
// It also writes <out>.questions with every question text, for the reranker's query length.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"kb/internal/corpus"
	"kb/internal/textproc"
)

type row struct {
	Bench      string `json:"bench"`
	Target     int    `json:"target"`
	DocID      string `json:"doc_id"`
	Ord        int    `json:"ord"`
	Tokens     int    `json:"o200k_chunk"`      // chunk text only, as ChunkDoc counts it
	Searchable int    `json:"o200k_searchable"` // header + "\n" + chunk text
	Text       string `json:"searchable"`
}

func main() {
	data := flag.String("data", "data/raw", "raw dataset directory")
	out := flag.String("out", "chunks.jsonl", "output file")
	targetsFlag := flag.String("targets", "128,256,512", "comma-separated chunk targets")
	flag.Parse()
	var targets []int
	for _, s := range strings.Split(*targetsFlag, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		check(err)
		targets = append(targets, n)
	}

	mhr, err := corpus.LoadMHR(filepath.Join(*data, "multihop_rag", "corpus.json"), filepath.Join(*data, "multihop_rag", "MultiHopRAG.json"))
	check(err)
	msq, err := corpus.LoadMuSiQue(filepath.Join(*data, "musique", "data", "musique_ans_v1.0_dev.jsonl"))
	check(err)

	f, err := os.Create(*out)
	check(err)
	defer f.Close()
	enc := json.NewEncoder(f)
	for _, s := range []struct {
		bench string
		set   *corpus.Set
	}{{"mhr", mhr}, {"musique", msq}} {
		ids := make([]string, 0, len(s.set.Docs))
		for id := range s.set.Docs {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, target := range targets {
			n := 0
			for _, id := range ids {
				d := s.set.Docs[id]
				for _, c := range textproc.ChunkDoc(d.ID, d.Text, target) {
					t := d.Header() + "\n" + d.Text[c.Start:c.End]
					check(enc.Encode(row{s.bench, target, d.ID, c.Ord, c.Tokens, textproc.Count(t), t}))
					n++
				}
			}
			fmt.Printf("%-8s target=%d docs=%d chunks=%d\n", s.bench, target, len(ids), n)
		}
	}

	qf, err := os.Create(*out + ".questions")
	check(err)
	defer qf.Close()
	qenc := json.NewEncoder(qf)
	for _, set := range []*corpus.Set{mhr, msq} {
		for _, q := range set.Questions {
			check(qenc.Encode(map[string]string{"bench": q.Bench, "id": q.ID, "text": q.Text}))
		}
	}
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
