package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/metrics"
	"kb/internal/runlog"
)

// QScore is the per-question result, derived only from the stage output and gold labels.
type QScore struct {
	Key              string  `json:"key"` // benchmark/qid
	Type             string  `json:"type"`
	Parsed           float64 `json:"parsed"`
	Correct          float64 `json:"correct"`           // the shown answer, after the output gate (ADR-0003 section 3.6)
	CorrectGenerated float64 `json:"correct_generated"` // the generated answer, before the gate
	F1               float64 `json:"f1"`                // MuSiQue only (ADR-0003 section 3.2)
	HasF1            bool    `json:"has_f1"`
	Abstained        float64 `json:"abstained"`
	Clean            float64 `json:"citation_clean"`
	Claims           int     `json:"claims"`
	Unsourced        int     `json:"provenance_failures"` // factual claims without a valid citation: removed by the output gate (ADR-0003 section 3.6)
	GateAbstain      float64 `json:"gate_abstained"`      // an answer the gate shows as the abstention: no sourced sentence left
	Citations        int     `json:"citations"`
	Invalid          int     `json:"invalid_citations"`
	DocsCited        int     `json:"distinct_docs_cited"`
	PromptTok        int     `json:"prompt_tokens"`
	CompTok          int     `json:"completion_tokens"`
	ReasonTok        int     `json:"reasoning_tokens"`
	LatencyMs        int64   `json:"latency_ms"`
	FinishLength     bool    `json:"finish_length"`
	OffLabel         bool    `json:"off_label"` // MultiHop-RAG comparison or temporal label other than Yes/No (ADR-0003 section 3.3)
}

func scoreRecord(q *corpus.Question, r GenRecord) QScore {
	s := QScore{Key: q.Bench + "/" + q.ID, Type: q.Type, PromptTok: r.Usage.PromptTokens,
		CompTok: r.Usage.CompletionTokens, ReasonTok: r.Usage.ReasoningTokens, LatencyMs: r.Usage.LatencyMs,
		FinishLength: r.Usage.FinishReason == "length"}
	if g := metrics.NormMHR(q.Answers[0]); q.Bench == "mhr" && (q.Type == "comparison" || q.Type == "temporal") && g != "yes" && g != "no" {
		s.OffLabel = true
	}
	// Answer metrics grade the answer the system shows, after the output gate; accuracy before
	// the gate is kept alongside (ADR-0003 section 3.6).
	shown, _, _ := answer.Shown(r.Output, r.Claims)
	exact := func(a string) float64 {
		if q.Bench == "mhr" {
			return metrics.EM(a, q.Answers, metrics.NormMHR)
		}
		return metrics.EM(a, q.Answers, metrics.NormSQuAD)
	}
	s.Correct = exact(shown.Answer)
	if q.Bench == "musique" {
		s.F1, s.HasF1 = metrics.F1(shown.Answer, q.Answers), true
	}
	if answer.IsAbstention(shown.Answer) {
		s.Abstained = 1
	}
	if !r.Output.Parsed {
		s.GateAbstain = 1 // an unparsed reply has no sourced sentence, so it is shown as the abstention
		return s
	}
	s.Parsed = 1
	s.CorrectGenerated = exact(r.Output.Answer)
	if answer.IsAbstention(r.Output.Answer) {
		return s // an abstention describes the evidence: it makes no factual claims (ADR-0003 section 3.6)
	}
	s.GateAbstain = s.Abstained // a claiming answer shown as the abstention: no sourced sentence left
	// Provenance and citation metrics use the generated reply (ADR-0003 section 3.6).
	docs := map[string]bool{}
	for _, c := range r.Claims {
		s.Claims++
		sourced := false
		for _, ct := range c.Citations {
			s.Citations++
			if !ct.Valid {
				s.Invalid++
			} else {
				sourced = true
				docs[ct.DocID] = true
			}
		}
		if !sourced {
			s.Unsourced++
		}
	}
	s.DocsCited = len(docs)
	if s.Claims > 0 && s.Invalid == 0 && s.Unsourced == 0 {
		s.Clean = 1
	}
	return s
}

// scoreClosed scores a closed-book (B0) reply on its own answer: it has no sources, so the
// output gate doesn't apply and it makes no cited claims (ADR-0003 section 2.1). An unparsed
// reply is shown as the abstention, as for every system.
func scoreClosed(q *corpus.Question, r GenRecord) QScore {
	s := scoreRecord(q, GenRecord{QID: r.QID, Output: r.Output, Raw: r.Raw, Usage: r.Usage})
	s.GateAbstain = 0
	if r.Output.Parsed {
		s.Correct, s.Abstained = s.CorrectGenerated, 0
		if answer.IsAbstention(r.Output.Answer) {
			s.Abstained = 1
		}
		if s.HasF1 {
			s.F1 = metrics.F1(r.Output.Answer, q.Answers)
		}
	}
	return s
}

// scoreGenRun rebuilds a generate run's per-question scores from its raw replies (ADR-0004:
// parsing rules may change; raw outputs don't) and writes them to scores.jsonl.
func scoreGenRun(dir, dataDir string, sets map[string]*corpus.Set) (RunConfig, []QScore, error) {
	var cfg RunConfig
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, nil, err
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return cfg, nil, err
	}
	k := cfg.Bench + "/" + cfg.Split
	if sets[k] == nil {
		if sets[k], err = loadSet(dataDir, cfg.Bench, cfg.Split); err != nil {
			return cfg, nil, err
		}
	}
	var scores []QScore
	err = runlog.Read(dir, "generate", func(line []byte) error {
		var r GenRecord
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		q := sets[k].Question(r.QID)
		if q == nil {
			return fmt.Errorf("%s: unknown qid %s", dir, r.QID)
		}
		r.Output = answer.Parse(r.Raw)
		if cfg.PromptVersion == answer.ClosedPromptVersion {
			scores = append(scores, scoreClosed(q, r))
			return nil
		}
		r.Claims = answer.Claims(r.Output.Explanation, r.Context)
		scores = append(scores, scoreRecord(q, r))
		return nil
	})
	if err != nil {
		return cfg, nil, err
	}
	return cfg, scores, writeScores(dir, scores)
}

type runScores struct {
	dir    string
	cfg    RunConfig
	scores []QScore
}

func runScore(args []string) error {
	fs := newFlags("score")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	fs.Parse(args)
	if fs.NArg() == 0 {
		return fmt.Errorf("usage: kb score <run-dir>...")
	}
	sets := map[string]*corpus.Set{}
	var runs []runScores
	var rdirs []string
	for _, dir := range fs.Args() {
		if _, err := os.Stat(filepath.Join(dir, "generate.jsonl")); os.IsNotExist(err) {
			rdirs = append(rdirs, dir) // a retrieval-only run (ADR-0007)
			continue
		}
		cfg, scores, err := scoreGenRun(dir, *dataDir, sets)
		if err != nil {
			return err
		}
		rs := runScores{dir: dir, cfg: cfg, scores: scores}
		runs = append(runs, rs)
	}

	if len(rdirs) > 0 {
		if err := scoreRetrieveRuns(rdirs, *dataDir); err != nil {
			return err
		}
	}
	if len(runs) == 0 {
		return nil
	}
	fmt.Println("Per run")
	printHeader()
	for _, r := range runs {
		printRow(r.cfg.System+" "+r.cfg.Bench+" "+shortModel(r.cfg.Model)+" "+r.cfg.PromptVersion, r.scores)
		for _, t := range types(r.scores) {
			printRow("  "+t, filterType(r.scores, t))
		}
		if off := filter(r.scores, func(s QScore) bool { return s.OffLabel }); len(off) > 0 {
			printRow("  label not yes/no", off)
			printRow("  all but those", filter(r.scores, func(s QScore) bool { return !s.OffLabel }))
		}
	}

	// Pool runs of the same split, system, generator and prompt version (C1 across benchmarks);
	// with exactly two groups, compare them paired: the second given minus the first.
	pooled := map[string][]QScore{}
	var groups []string
	for _, r := range runs {
		g := r.cfg.Split + " " + r.cfg.System + " " + shortModel(r.cfg.Model) + " " + r.cfg.PromptVersion
		if _, ok := pooled[g]; !ok {
			groups = append(groups, g)
		}
		pooled[g] = append(pooled[g], r.scores...)
	}
	fmt.Println("\nPooled by system and generator")
	printHeader()
	for _, g := range groups {
		printRow(g, pooled[g])
	}
	if len(groups) == 2 {
		comparePaired(groups[1], groups[0], pooled[groups[1]], pooled[groups[0]])
	}
	return nil
}

func writeScores(dir string, ss []QScore) error {
	f, err := os.Create(filepath.Join(dir, "scores.jsonl"))
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	for _, s := range ss {
		if err := enc.Encode(s); err != nil {
			return err
		}
	}
	return nil
}

func comparePaired(a, b string, sa, sb []QScore) {
	idx := map[string]QScore{}
	for _, s := range sb {
		idx[s.Key] = s
	}
	failed := func(s QScore) float64 {
		if s.Unsourced > 0 {
			return 1
		}
		return 0
	}
	var acA, acB, agA, agB, pfA, pfB, clA, clB []float64
	for _, s := range sa {
		if o, ok := idx[s.Key]; ok {
			acA, acB = append(acA, s.Correct), append(acB, o.Correct)
			agA, agB = append(agA, s.CorrectGenerated), append(agB, o.CorrectGenerated)
			pfA, pfB = append(pfA, failed(s)), append(pfB, failed(o))
			if s.Claims > 0 && o.Claims > 0 {
				clA, clB = append(clA, s.Clean), append(clB, o.Clean)
			}
		}
	}
	fmt.Printf("\nPaired: %s minus %s on %d shared questions (95%% bootstrap CI, 10k resamples)\n", a, b, len(acA))
	d, lo, hi := metrics.PairedBootstrap(acA, acB, 10000)
	fmt.Printf("  answer accuracy (shown answer)   %+6.1f pts  [%+.1f, %+.1f]\n", 100*d, 100*lo, 100*hi)
	d, lo, hi = metrics.PairedBootstrap(agA, agB, 10000)
	fmt.Printf("  accuracy before the gate         %+6.1f pts  [%+.1f, %+.1f]\n", 100*d, 100*lo, 100*hi)
	d, lo, hi = metrics.PairedBootstrap(pfA, pfB, 10000)
	fmt.Printf("  answers with a provenance failure %+5.1f pts  [%+.1f, %+.1f]\n", 100*d, 100*lo, 100*hi)
	d, lo, hi = metrics.PairedBootstrap(clA, clB, 10000)
	fmt.Printf("  citation-clean (%d both claiming) %+5.1f pts  [%+.1f, %+.1f]\n", len(clA), 100*d, 100*lo, 100*hi)
}

// printHeader: acc grades the shown answer, acc.gen the generated one; clean is over answers that make factual claims; unsrc is the share of factual
// claims without a valid citation (provenance failures, which the output gate removes); gated is
// the share of answers the gate shows as the abstention (ADR-0003 section 3.6).
func printHeader() {
	fmt.Printf("  %-44s %4s %7s %7s %7s %7s %7s %7s %7s %7s %7s %6s %6s %6s %5s\n",
		"", "n", "parsed", "acc", "acc.gen", "f1", "abstain", "clean", "unsrc", "gated", "invalid", "in", "out", "reason", "ms")
}

func printRow(label string, ss []QScore) {
	n := float64(len(ss))
	if n == 0 {
		return
	}
	var nf1 float64
	var parsed, acc, accGen, f1, abst, clean, claiming, claims, unsourced, gated, cits, invalid, in, out, rsn, ms float64
	for _, s := range ss {
		parsed += s.Parsed
		acc += s.Correct
		accGen += s.CorrectGenerated
		if s.HasF1 {
			f1 += s.F1
			nf1++
		}
		abst += s.Abstained
		clean += s.Clean
		if s.Claims > 0 {
			claiming++
		}
		claims += float64(s.Claims)
		unsourced += float64(s.Unsourced)
		gated += s.GateAbstain
		cits += float64(s.Citations)
		invalid += float64(s.Invalid)
		in += float64(s.PromptTok)
		out += float64(s.CompTok)
		rsn += float64(s.ReasonTok)
		ms += float64(s.LatencyMs)
	}
	pct := func(x float64) string { return fmt.Sprintf("%6.1f%%", 100*x/n) }
	ratio := func(a, b float64) string {
		if b == 0 {
			return "    -  "
		}
		return fmt.Sprintf("%6.1f%%", 100*a/b)
	}
	f1s := "     - "
	if nf1 == n {
		f1s = fmt.Sprintf("%6.1f%%", 100*f1/nf1)
	}
	fmt.Printf("  %-44s %4d %7s %7s %7s %7s %7s %7s %7s %7s %7s %6.0f %6.0f %6.0f %5.0f\n",
		label, len(ss), pct(parsed), pct(acc), pct(accGen), f1s, pct(abst), ratio(clean, claiming), ratio(unsourced, claims), pct(gated), ratio(invalid, cits),
		in/n, out/n, rsn/n, ms/n)
}

func types(ss []QScore) []string {
	m := map[string]bool{}
	for _, s := range ss {
		m[s.Type] = true
	}
	var out []string
	for t := range m {
		out = append(out, t)
	}
	sort.Strings(out)
	return out
}

func filterType(ss []QScore, t string) []QScore {
	return filter(ss, func(s QScore) bool { return s.Type == t })
}

func filter(ss []QScore, keep func(QScore) bool) []QScore {
	var out []QScore
	for _, s := range ss {
		if keep(s) {
			out = append(out, s)
		}
	}
	return out
}

func shortModel(m string) string {
	if i := strings.LastIndex(m, "/"); i >= 0 {
		return m[i+1:]
	}
	return m
}
