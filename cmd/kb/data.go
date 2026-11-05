package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"kb/internal/corpus"
)

// loadSet loads the documents and questions a benchmark split draws from: MultiHop-RAG has
// one file; MuSiQue tunes on train and evaluates on dev (ADR-0003 section 1.5).
func loadSet(dataDir, bench, split string) (*corpus.Set, error) {
	switch bench {
	case "mhr":
		d := filepath.Join(dataDir, "multihop_rag")
		return corpus.LoadMHR(filepath.Join(d, "corpus.json"), filepath.Join(d, "MultiHopRAG.json"))
	case "musique":
		file := "musique_ans_v1.0_dev.jsonl"
		if split == "tuning" {
			file = "musique_ans_v1.0_train.jsonl"
		}
		return corpus.LoadMuSiQue(filepath.Join(dataDir, "musique", "data", file))
	}
	return nil, fmt.Errorf("unknown benchmark %q (want mhr or musique)", bench)
}

func splitPath(splitsDir, bench, split string) string {
	return filepath.Join(splitsDir, bench+"_"+split+".txt")
}

// readSplit returns the committed id list and a hash of it for run configs.
func readSplit(splitsDir, bench, split string) ([]string, string, error) {
	p := splitPath(splitsDir, bench, split)
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, "", fmt.Errorf("%w (run `kb split` first)", err)
	}
	var ids []string
	sc := bufio.NewScanner(strings.NewReader(string(b)))
	for sc.Scan() {
		if s := strings.TrimSpace(sc.Text()); s != "" {
			ids = append(ids, s)
		}
	}
	h := sha256.Sum256(b)
	return ids, hex.EncodeToString(h[:])[:12], nil
}

func writeSplit(splitsDir, bench, split string, qs []*corpus.Question) error {
	if err := os.MkdirAll(splitsDir, 0o755); err != nil {
		return err
	}
	var b strings.Builder
	for _, q := range qs {
		b.WriteString(q.ID + "\n")
	}
	return os.WriteFile(splitPath(splitsDir, bench, split), []byte(b.String()), 0o644)
}
