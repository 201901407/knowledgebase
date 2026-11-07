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
	"kb/internal/judge"
	"kb/internal/metrics"
)

// ReportRuns is a benchmark's committed run list: the run directory behind every row of its
// results file (ADR-0004 section 8).
type ReportRuns struct {
	Bench   string            `json:"benchmark"`
	Split   string            `json:"split"`
	Context map[string]string `json:"context"`         // system -> retrieve run (B3, S, S-<ablation>)
	Answers map[string]string `json:"answers"`         // system -> generate run (B3, S, C1, S-<ablation>)
	Judge   map[string]string `json:"judge,omitempty"` // system -> judge run (B3, S, C1)
	// JudgeQuestions limits the judge to the first K ids of the committed split list (0: all);
	// ADR-0003 section 3.4.
	JudgeQuestions int `json:"judge_questions,omitempty"`
	// JudgeRepeats are pairs of judge runs over the same answers, differing only in the JSON
	// mode; their agreement measures run-to-run variation (ADR-0003 section 3.4).
	JudgeRepeats []struct {
		A string `json:"a"`
		B string `json:"b"`
	} `json:"judge_repeats,omitempty"`
	History struct {
		Context map[string]string `json:"context"` // system -> retrieve run in context format v1
		Answers map[string]string `json:"answers"` // system -> generate run with answer-v1
	} `json:"history"`
}

// runReport writes results/<benchmark>.md from the runs a run list names.
func runReport(args []string) error {
	fs := newFlags("report")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	splitsDir := fs.String("splits", "data/splits", "committed split id lists")
	fs.Parse(args)
	if fs.NArg() != 1 {
		return fmt.Errorf("usage: kb report results/<benchmark>_runs.json")
	}
	b, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	var rl ReportRuns
	if err := json.Unmarshal(b, &rl); err != nil {
		return fmt.Errorf("%s: %w", fs.Arg(0), err)
	}
	ctx, err := loadContextRuns(rl, rl.Context, answer.ContextFormat, *dataDir)
	if err != nil {
		return err
	}
	ctxV1, err := loadContextRuns(rl, rl.History.Context, "", *dataDir)
	if err != nil {
		return err
	}
	sets := map[string]*corpus.Set{}
	ans, err := loadAnswerRuns(rl, rl.Answers, answer.PromptVersion, rl.Context, *dataDir, sets)
	if err != nil {
		return err
	}
	ansV1, err := loadAnswerRuns(rl, rl.History.Answers, "answer-v1", rl.History.Context, *dataDir, sets)
	if err != nil {
		return err
	}
	jd := judged{scores: map[string][]JScore{}, questions: rl.JudgeQuestions}
	var scope map[string]bool
	if rl.JudgeQuestions > 0 {
		ids, _, err := readSplit(*splitsDir, rl.Bench, rl.Split)
		if err != nil {
			return err
		}
		if rl.JudgeQuestions > len(ids) {
			return fmt.Errorf("judge_questions %d, but the split has %d", rl.JudgeQuestions, len(ids))
		}
		jd.total = len(ids)
		scope = map[string]bool{}
		for _, id := range ids[:rl.JudgeQuestions] {
			scope[id] = true
		}
	}
	for _, sys := range sortedKeys(rl.Judge) {
		if jd.scores[sys], err = loadJudgeRun(rl, sys, rl.Judge[sys], scope, *dataDir, sets); err != nil {
			return err
		}
	}
	for _, pr := range rl.JudgeRepeats {
		a, err := loadJudgePair(pr.A, pr.B, *dataDir, sets)
		if err != nil {
			return err
		}
		for i := range a {
			jd.repeat[i] += a[i]
		}
	}
	var fl floorRows
	if rl.Bench == "mhr" {
		ids, _, err := readSplit(*splitsDir, rl.Bench, rl.Split)
		if err != nil {
			return err
		}
		k := rl.Bench + "/" + rl.Split
		if sets[k] == nil {
			if sets[k], err = loadSet(*dataDir, rl.Bench, rl.Split); err != nil {
				return err
			}
		}
		if fl, err = floors(sets[k], ids); err != nil {
			return err
		}
	}
	var w strings.Builder
	writeReport(&w, rl, ctx, ctxV1, ans, ansV1, jd, fl)
	out := filepath.Join(filepath.Dir(fs.Arg(0)), rl.Bench+".md")
	if err := os.WriteFile(out, []byte(w.String()), 0o644); err != nil {
		return err
	}
	fmt.Println("wrote", out)
	return nil
}

// loadContextRuns scores each retrieve run after checking its config matches its row.
func loadContextRuns(rl ReportRuns, runs map[string]string, format, dataDir string) (map[string][]CScore, error) {
	out := map[string][]CScore{}
	for _, sys := range sortedKeys(runs) {
		cfg, ss, _, err := scoreRetrieveRun(runs[sys], dataDir)
		if err != nil {
			return nil, err
		}
		if cfg.Bench != rl.Bench || cfg.Split != rl.Split || cfg.System != sys || cfg.ContextFormat != format {
			return nil, fmt.Errorf("%s: config is %s %s %s %q, but the run list wants %s %s %s %q",
				runs[sys], cfg.Bench, cfg.Split, cfg.System, cfg.ContextFormat, rl.Bench, rl.Split, sys, format)
		}
		if err := writeJSONL(filepath.Join(runs[sys], "scores.jsonl"), ss); err != nil { // what the audits compare against
			return nil, err
		}
		out[sys] = ss
	}
	return out, nil
}

// loadAnswerRuns scores each generate run after checking its config matches its row and that it
// answered the listed retrieve run (C1 has none).
func loadAnswerRuns(rl ReportRuns, runs map[string]string, prompt string, retrieve map[string]string, dataDir string,
	sets map[string]*corpus.Set) (map[string][]QScore, error) {
	out := map[string][]QScore{}
	for _, sys := range sortedKeys(runs) {
		cfg, ss, err := scoreGenRun(runs[sys], dataDir, sets)
		if err != nil {
			return nil, err
		}
		want, wantPrompt, wantSHA := "", prompt, answer.PromptHash()
		switch sys {
		case "B0": // closed book (ADR-0003 section 2.1)
			wantPrompt, wantSHA = answer.ClosedPromptVersion, answer.ClosedPromptHash()
		case "C1":
		default:
			want = filepath.Base(retrieve[sys])
		}
		if cfg.Bench != rl.Bench || cfg.Split != rl.Split || cfg.System != sys || cfg.PromptVersion != wantPrompt ||
			(wantPrompt != "answer-v1" && cfg.PromptSHA != wantSHA) || cfg.Retrieve != want {
			return nil, fmt.Errorf("%s: config is %s %s %s %s (retrieve %q), but the run list wants %s %s %s %s (retrieve %q)",
				runs[sys], cfg.Bench, cfg.Split, cfg.System, cfg.PromptVersion, cfg.Retrieve, rl.Bench, rl.Split, sys, wantPrompt, want)
		}
		out[sys] = ss
	}
	return out, nil
}

func sortedKeys[V any](m map[string]V) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

// pct formats a share as a percentage with one decimal.
func pct(x float64) string { return fmt.Sprintf("%.1f%%", 100*x) }

// paired returns a's and b's values of f on the keys both have and keep accepts, in key order.
func paired[T any](a, b []T, key func(T) string, keep func(T) bool, f func(T) float64) (xa, xb []float64) {
	idx := map[string]T{}
	for _, s := range b {
		idx[key(s)] = s
	}
	for _, s := range a {
		if o, ok := idx[key(s)]; ok && keep(s) && keep(o) {
			xa, xb = append(xa, f(s)), append(xb, f(o))
		}
	}
	return xa, xb
}

// diff formats a paired bootstrap difference a − b in points with its 95% CI (ADR-0003 section 4).
func diff(xa, xb []float64) string {
	if len(xa) == 0 {
		return "–"
	}
	d, lo, hi := metrics.PairedBootstrap(xa, xb, 10000)
	return fmt.Sprintf("%+.1f [%+.1f, %+.1f] (n=%d)", 100*d, 100*lo, 100*hi, len(xa))
}

func mean[T any](ss []T, keep func(T) bool, f func(T) float64) (float64, int) {
	var sum float64
	n := 0
	for _, s := range ss {
		if keep(s) {
			sum += f(s)
			n++
		}
	}
	if n == 0 {
		return 0, 0
	}
	return sum / float64(n), n
}

var (
	cKey       = func(s CScore) string { return s.Key }
	qKey       = func(s QScore) string { return s.Key }
	allC       = func(CScore) bool { return true }
	allQ       = func(QScore) bool { return true }
	answerable = func(s QScore) bool { return s.Type != "null" }
	null       = func(s QScore) bool { return s.Type == "null" }
	claims     = func(s QScore) bool { return s.Claims > 0 }
	aeOf       = func(s CScore) float64 { return s.AllEvidence }
	accOf      = func(s QScore) float64 { return s.Correct }
	genOf      = func(s QScore) float64 { return s.CorrectGenerated }
	abstOf     = func(s QScore) float64 { return s.Abstained }
)

func ofType(t string) func(QScore) bool  { return func(s QScore) bool { return s.Type == t } }
func ofCType(t string) func(CScore) bool { return func(s CScore) bool { return s.Type == t } }

// judged holds the judge's per-answer counts by system, and the repeat pass's agreement with
// pass 1: answers, claims, claims agreeing, citations, citations agreeing.
type judged struct {
	scores           map[string][]JScore
	questions, total int // the judge's scope: the first questions of total in the split list (0: all)
	repeat           [5]int
}

// floorRows holds F1 and F2 scored on the split (ADR-0003 section 2.2), and F1's answer per type.
type floorRows struct {
	f1, f2  []QScore
	answers map[string]string
}

// floors scores F1, the most common gold answer per question type among the benchmark's
// questions outside the split (ties: alphabetically first), and F2, always "Yes". Both are
// graded as given, like a closed-book answer.
func floors(set *corpus.Set, ids []string) (floorRows, error) {
	in := map[string]bool{}
	for _, id := range ids {
		in[id] = true
	}
	counts := map[string]map[string]int{}
	for _, q := range set.Questions {
		if in[q.ID] {
			continue
		}
		if counts[q.Type] == nil {
			counts[q.Type] = map[string]int{}
		}
		counts[q.Type][metrics.NormMHR(q.Answers[0])]++
	}
	fl := floorRows{answers: map[string]string{}}
	for t, c := range counts {
		best := ""
		for _, a := range sortedKeys(c) {
			if best == "" || c[a] > c[best] {
				best = a
			}
		}
		fl.answers[t] = best
	}
	graded := func(q *corpus.Question, a string) QScore {
		return scoreClosed(q, GenRecord{QID: q.ID, Output: answer.Output{Parsed: true, Answer: a}})
	}
	for _, id := range ids {
		q := set.Question(id)
		if q == nil {
			return fl, fmt.Errorf("split id %s not in dataset", id)
		}
		a, ok := fl.answers[q.Type]
		if !ok {
			return fl, fmt.Errorf("no question of type %s outside the split", q.Type)
		}
		fl.f1 = append(fl.f1, graded(q, a))
		fl.f2 = append(fl.f2, graded(q, "Yes"))
	}
	return fl, nil
}

func writeReport(w *strings.Builder, rl ReportRuns, ctx, ctxV1 map[string][]CScore, ans, ansV1 map[string][]QScore, jd judged, fl floorRows) {
	p := func(f string, a ...any) { fmt.Fprintf(w, f+"\n", a...) }
	p("# %s %s results", rl.Bench, rl.Split)
	p("")
	p("Generated by `make eval` (`kb report`) from the committed raw outputs; do not edit by hand.")
	p("Every interval is a paired bootstrap 95%% CI (10,000 resamples, fixed seed), in points (ADR-0003 section 4).")
	p("Context format: `%s`. Answer prompt: `%s` (`%s`).", answer.ContextFormat, answer.PromptVersion, answer.PromptHash())
	p("")
	p("## Runs")
	p("")
	p("| Row | Run |")
	p("|---|---|")
	for _, g := range []struct {
		kind string
		runs map[string]string
	}{{"context", rl.Context}, {"answers", rl.Answers}, {"judge", rl.Judge},
		{"context, v1", rl.History.Context}, {"answers, answer-v1", rl.History.Answers}} {
		for _, sys := range sortedKeys(g.runs) {
			p("| %s %s | `%s` |", sys, g.kind, g.runs[sys])
		}
	}
	for _, pr := range rl.JudgeRepeats {
		p("| judge repeat | `%s` and `%s` |", pr.A, pr.B)
	}

	// 1. Context
	p("")
	p("## 1. Context (answerable questions; ADR-0007 section 5)")
	p("")
	p("| System | n | All-evidence coverage | Evidence recall | Hits@10 | MRR@10 | Evidence tokens | Chunks | Documents |")
	p("|---|---|---|---|---|---|---|---|---|")
	for _, sys := range sortedKeys(ctx) {
		ss := ctx[sys]
		ae, n := mean(ss, allC, aeOf)
		rc, _ := mean(ss, allC, func(s CScore) float64 { return s.Recall })
		h, _ := mean(ss, allC, func(s CScore) float64 { return s.Hits10 })
		m, _ := mean(ss, allC, func(s CScore) float64 { return s.MRR10 })
		tk, _ := mean(ss, allC, func(s CScore) float64 { return float64(s.EvidenceTokens) })
		ch, _ := mean(ss, allC, func(s CScore) float64 { return float64(s.Chunks) })
		dc, _ := mean(ss, allC, func(s CScore) float64 { return float64(s.Docs) })
		p("| %s | %d | %s | %s | %s | %.3f | %.0f | %.1f | %.1f |", sys, n, pct(ae), pct(rc), pct(h), m, tk, ch, dc)
	}
	types := map[string]bool{}
	for _, s := range ctx["S"] {
		types[s.Type] = true
	}
	p("")
	p("All-evidence coverage by question type:")
	p("")
	p("| Type | B3 | S |")
	p("|---|---|---|")
	for _, t := range sortedKeys(types) {
		b3, n := mean(ctx["B3"], ofCType(t), aeOf)
		s, _ := mean(ctx["S"], ofCType(t), aeOf)
		p("| %s (n=%d) | %s | %s |", t, n, pct(b3), pct(s))
	}
	var ms Misses
	for _, s := range ctx["S"] {
		if s.Miss != nil {
			ms.Budget, ms.Retrieval, ms.Split = ms.Budget+s.Miss.Budget, ms.Retrieval+s.Miss.Retrieval, ms.Split+s.Miss.Split
		}
	}
	if n := ms.Budget + ms.Retrieval + ms.Split; n > 0 {
		f := func(x int) string { return fmt.Sprintf("%d (%.0f%%)", x, 100*float64(x)/float64(n)) }
		p("")
		p("S's missing gold facts (ADR-0008 section 3): %d in all; budget %s, retrieval %s, split %s.", n, f(ms.Budget), f(ms.Retrieval), f(ms.Split))
	}

	// 2. Answers
	p("")
	p("## 2. Answers (ADR-0003 section 3; answer metrics grade the shown answer, section 3.6)")
	p("")
	p("| System | n | Accuracy | Before the gate | Null correctly declined | Wrong abstain (answerable) | Citation-clean | Sentences removed by the gate | Shown as abstention | Cites 2+ documents |")
	p("|---|---|---|---|---|---|---|---|---|---|")
	for _, sys := range sortedKeys(ans) {
		if sys == "B0" { // a reference row, below
			continue
		}
		ss := ans[sys]
		acc, n := mean(ss, allQ, accOf)
		gen, _ := mean(ss, allQ, genOf)
		nc, nn := mean(ss, null, accOf)
		wa, _ := mean(ss, answerable, abstOf)
		cl, _ := mean(ss, claims, func(s QScore) float64 { return s.Clean })
		multi, _ := mean(ss, func(s QScore) bool { return claims(s) && answerable(s) }, func(s QScore) float64 {
			if s.DocsCited >= 2 {
				return 1
			}
			return 0
		})
		var sent, removed, gated int
		for _, s := range ss {
			sent, removed, gated = sent+s.Claims, removed+s.Unsourced, gated+int(s.GateAbstain)
		}
		ncs := "–"
		if nn > 0 {
			ncs = fmt.Sprintf("%d / %d", int(nc*float64(nn)+0.5), nn)
		}
		p("| %s | %d | %s | %s | %s | %s | %s | %d / %d (%s) | %d | %s |", sys, n, pct(acc), pct(gen), ncs, pct(wa), pct(cl),
			removed, sent, pct(float64(removed)/float64(max(sent, 1))), gated, pct(multi))
	}
	qtypes := map[string]bool{}
	for _, s := range ans["S"] {
		qtypes[s.Type] = true
	}
	p("")
	p("Accuracy by question type, and without the comparison and temporal questions labelled other than Yes/No (ADR-0003 section 3.3):")
	p("")
	p("| Rows | B3 | S | C1 |")
	p("|---|---|---|---|")
	row := func(label string, keep func(QScore) bool) {
		var cells []string
		n := 0
		for _, sys := range []string{"B3", "S", "C1"} {
			v, k := mean(ans[sys], keep, accOf)
			if k == 0 {
				cells = append(cells, "–")
				continue
			}
			cells = append(cells, pct(v))
			if sys == "S" {
				n = k
			}
		}
		p("| %s (n=%d) | %s |", label, n, strings.Join(cells, " | "))
	}
	for _, t := range sortedKeys(qtypes) {
		row(t, ofType(t))
	}
	row("label not Yes/No", func(s QScore) bool { return s.OffLabel })
	row("all but those", func(s QScore) bool { return !s.OffLabel })

	if fl.f1 != nil || ans["B0"] != nil {
		p("")
		p("Reference rows, which calibrate the numbers above and aren't competitors (ADR-0003 sections 2.1–2.2). F1 answers the most common answer of each question type among the questions outside this split; F2 always answers \"Yes\"; B0 is the same model answering from its own knowledge, with no evidence. All three are graded on their answers as given.")
		p("")
		p("| Rows | F1 | F2 | B0 |")
		p("|---|---|---|---|")
		ref := func(label string, keep func(QScore) bool) {
			var cells []string
			n := 0
			for _, ss := range [][]QScore{fl.f1, fl.f2, ans["B0"]} {
				v, k := mean(ss, keep, accOf)
				if k == 0 {
					cells = append(cells, "–")
					continue
				}
				cells, n = append(cells, pct(v)), k
			}
			p("| %s (n=%d) | %s |", label, n, strings.Join(cells, " | "))
		}
		ref("all questions", allQ)
		for _, t := range sortedKeys(qtypes) {
			ref(t, ofType(t))
		}
		if b0 := ans["B0"]; b0 != nil {
			wa, _ := mean(b0, answerable, abstOf)
			p("")
			p("B0 abstains on %s of answerable questions.", pct(wa))
		}
		if fl.answers != nil {
			var parts []string
			for _, t := range sortedKeys(fl.answers) {
				parts = append(parts, fmt.Sprintf("%s %q", t, fl.answers[t]))
			}
			p("")
			p("F1's answer per type: %s.", strings.Join(parts, ", "))
		}
	}

	// 3. Pre-declared tests
	p("")
	p("## 3. Pre-declared comparisons (ADR-0003 section 4)")
	p("")
	p("S − B3:")
	p("")
	p("| Metric | S − B3 |")
	p("|---|---|")
	p("| All-evidence coverage | %s |", diff(paired(ctx["S"], ctx["B3"], cKey, allC, aeOf)))
	p("| Accuracy | %s |", diff(paired(ans["S"], ans["B3"], qKey, allQ, accOf)))
	for _, t := range sortedKeys(qtypes) {
		if t == "null" { // its accuracy is the declined rate below
			continue
		}
		p("| Accuracy, %s | %s |", t, diff(paired(ans["S"], ans["B3"], qKey, ofType(t), accOf)))
	}
	p("| Null questions correctly declined | %s |", diff(paired(ans["S"], ans["B3"], qKey, null, accOf)))
	p("| Wrong abstain on answerable questions | %s |", diff(paired(ans["S"], ans["B3"], qKey, answerable, abstOf)))
	if len(jd.scores) > 0 {
		jkey := func(s JScore) string { return s.QID }
		xs, xb := paired(jd.scores["S"], jd.scores["B3"], jkey, func(JScore) bool { return true }, JScore.supportedShare)
		p("| Citation recall, per answer (judge, not yet validated; answers making claims in both, within the judge's scope) | %s |", diff(xs, xb))
	}
	onlyS, onlyB, pv := metrics.McNemar(paired(ans["S"], ans["B3"], qKey, allQ, accOf))
	p("")
	p("McNemar's exact test on accuracy: S right and B3 wrong on %d questions, the reverse on %d; p = %.4f.", onlyS, onlyB, pv)
	p("")
	p("S − each ablation (S−x removes one part, ADR-0008 section 7):")
	p("")
	p("| Ablation | All-evidence coverage | Accuracy |")
	p("|---|---|---|")
	for _, sys := range sortedKeys(ctx) {
		if !strings.HasPrefix(sys, "S-") {
			continue
		}
		a := "not generated"
		if _, ok := ans[sys]; ok {
			a = diff(paired(ans["S"], ans[sys], qKey, allQ, accOf))
		}
		p("| %s | %s | %s |", sys, diff(paired(ctx["S"], ctx[sys], cKey, allC, aeOf)), a)
	}

	// 4. Descriptive
	p("")
	p("## 4. Descriptive comparisons (not pre-declared tests)")
	p("")
	p("| Comparison | Difference |")
	p("|---|---|")
	for _, b := range []string{"B1", "B2"} {
		if ctx[b] != nil {
			p("| B3 − %s, all-evidence coverage | %s |", b, diff(paired(ctx["B3"], ctx[b], cKey, allC, aeOf)))
		}
	}
	if ans["B0"] != nil {
		p("| S − B0, accuracy | %s |", diff(paired(ans["S"], ans["B0"], qKey, allQ, accOf)))
	}
	p("| C1 − S, accuracy on answerable questions | %s |", diff(paired(ans["C1"], ans["S"], qKey, answerable, accOf)))
	p("| C1 − B3, accuracy on answerable questions | %s |", diff(paired(ans["C1"], ans["B3"], qKey, answerable, accOf)))
	p("| S − B3, accuracy before the gate | %s |", diff(paired(ans["S"], ans["B3"], qKey, allQ, genOf)))
	p("| S − B3, citation-clean (answers making claims in both) | %s |", diff(paired(ans["S"], ans["B3"], qKey, claims, func(s QScore) float64 { return s.Clean })))
	p("| S − B3, answers with a sentence removed by the gate | %s |", diff(paired(ans["S"], ans["B3"], qKey, allQ, func(s QScore) float64 {
		if s.Unsourced > 0 {
			return 1
		}
		return 0
	})))
	for _, sys := range sortedKeys(ctxV1) {
		p("| %s coverage, context format v2 − v1 | %s |", sys, diff(paired(ctx[sys], ctxV1[sys], cKey, allC, aeOf)))
	}
	for _, sys := range sortedKeys(ansV1) {
		p("| %s accuracy, %s − answer-v1 | %s |", sys, answer.PromptVersion, diff(paired(ans[sys], ansV1[sys], qKey, allQ, accOf)))
	}

	// 5. Judge
	if len(jd.scores) == 0 {
		return
	}
	p("")
	p("## 5. Citation support (LLM judge, ADR-0003 section 3.4)")
	p("")
	p("Judge prompt: `%s` (`%s`). **Not yet validated against hand labels** (ADR-0003 section 3.4). Every shown sentence is a claim; abstentions make none.", judge.PromptVersion, judge.PromptHash())
	if jd.questions > 0 {
		p("")
		p("Scope: the first %d of the %d questions in the committed split list (`data/splits/%s_%s.txt`), the same questions for every system (ADR-0003 section 3.4).", jd.questions, jd.total, rl.Bench, rl.Split)
	}
	p("")
	p("| System | Answers judged | Claims | Citation recall (claims supported) | Citations | Citation precision (citations relevant) |")
	p("|---|---|---|---|---|---|")
	for _, sys := range sortedKeys(jd.scores) {
		var c, sp, ct, rv int
		for _, s := range jd.scores[sys] {
			c, sp, ct, rv = c+s.Claims, sp+s.Supported, ct+s.Citations, rv+s.Relevant
		}
		p("| %s | %d | %d | %s | %d | %s |", sys, len(jd.scores[sys]), c, pct(float64(sp)/float64(max(c, 1))), ct, pct(float64(rv)/float64(max(ct, 1))))
	}
	if r := jd.repeat; r[0] > 0 {
		p("")
		p("Run-to-run agreement (two independent passes over the same %d answers, which differ only in the JSON mode): %d / %d claim verdicts agree (%s), %d / %d citation verdicts (%s).",
			r[0], r[2], r[1], pct(float64(r[2])/float64(max(r[1], 1))), r[4], r[3], pct(float64(r[4])/float64(max(r[3], 1))))
	}
}
