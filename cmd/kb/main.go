// Command kb is the knowledge-base CLI (ADR-0004 section 7, amended by ADR-0005).
//
//	kb split   write the tuning and eval id lists (ADR-0003 section 1)
//	kb ingest  chunk, embed and index a corpus (ADR-0006, ADR-0007)
//	kb eval    run one system over a split and record its stage outputs
//	kb score   rebuild metrics from recorded stage outputs (no API calls)
package main

import (
	"fmt"
	"os"
	"sort"

	"kb/internal/corpus"
	"kb/internal/split"
)

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	loadDotEnv()
	var err error
	switch os.Args[1] {
	case "split":
		err = runSplit(os.Args[2:])
	case "ingest":
		err = runIngest(os.Args[2:])
	case "eval":
		err = runEval(os.Args[2:])
	case "score":
		err = runScore(os.Args[2:])
	case "report":
		err = runReport(os.Args[2:])
	case "judge":
		err = runJudge(os.Args[2:])
	case "ask":
		err = runAsk(os.Args[2:])
	case "labels":
		err = runLabels(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "kb:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: kb <ask|split|ingest|eval|score|report|judge|labels> [flags]   (kb <command> -h for flags)")
	os.Exit(2)
}

func runSplit(args []string) error {
	fs := newFlags("split")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	splitsDir := fs.String("splits", "data/splits", "where id lists are written")
	fs.Parse(args)

	mhr, err := loadSet(*dataDir, "mhr", "")
	if err != nil {
		return err
	}
	tun, ev, err := split.MHR(mhr)
	if err != nil {
		return err
	}
	if err := writeAndReport(*splitsDir, "mhr", "tuning", tun); err != nil {
		return err
	}
	if err := writeAndReport(*splitsDir, "mhr", "eval", ev); err != nil {
		return err
	}

	train, err := loadSet(*dataDir, "musique", "tuning")
	if err != nil {
		return err
	}
	if tun, err = split.MuSiQue(train, 50, "musique-tuning"); err != nil {
		return err
	}
	if err := writeAndReport(*splitsDir, "musique", "tuning", tun); err != nil {
		return err
	}
	dev, err := loadSet(*dataDir, "musique", "eval")
	if err != nil {
		return err
	}
	if ev, err = split.MuSiQue(dev, 200, "musique-eval"); err != nil {
		return err
	}
	return writeAndReport(*splitsDir, "musique", "eval", ev)
}

func writeAndReport(dir, bench, name string, qs []*corpus.Question) error {
	if err := writeSplit(dir, bench, name, qs); err != nil {
		return err
	}
	counts := map[string]int{}
	for _, q := range qs {
		counts[q.Type]++
	}
	types := make([]string, 0, len(counts))
	for t := range counts {
		types = append(types, t)
	}
	sort.Strings(types)
	fmt.Printf("%-8s %-7s n=%-4d", bench, name, len(qs))
	for _, t := range types {
		fmt.Printf("  %s=%d", t, counts[t])
	}
	fmt.Println()
	return nil
}
