package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"kb/internal/corpus"
	"kb/internal/judge"
	"kb/internal/runlog"
)

// JScore is one judged answer's counts (ADR-0003 section 3.4).
type JScore struct {
	QID                 string
	Claims, Supported   int
	Citations, Relevant int
}

func (s JScore) supportedShare() float64 { return float64(s.Supported) / float64(s.Claims) }

func readJudgeConfig(dir string) (JudgeConfig, error) {
	var cfg JudgeConfig
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err == nil {
		err = json.Unmarshal(b, &cfg)
	}
	return cfg, err
}

// judgeRecords reads a judge run's records and checks each against the shown answer rebuilt now
// from the generate run it judged: the answer makes claims, and the judged claims and citations
// are exactly its own.
func judgeRecords(dir, gdir, dataDir string, sets map[string]*corpus.Set) (map[string]JudgeRecord, map[string]judgeItem, error) {
	var gcfg RunConfig
	b, err := os.ReadFile(filepath.Join(gdir, "config.json"))
	if err != nil {
		return nil, nil, err
	}
	if err := json.Unmarshal(b, &gcfg); err != nil {
		return nil, nil, err
	}
	k := gcfg.Bench + "/" + gcfg.Split
	if sets[k] == nil {
		if sets[k], err = loadSet(dataDir, gcfg.Bench, gcfg.Split); err != nil {
			return nil, nil, err
		}
	}
	list, err := judgeItems(gdir, gcfg, sets[k])
	if err != nil {
		return nil, nil, err
	}
	items := map[string]judgeItem{}
	for _, it := range list {
		items[it.qid] = it
	}
	recs := map[string]JudgeRecord{}
	err = runlog.Read(dir, "judge", func(line []byte) error {
		var r JudgeRecord
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		if _, dup := recs[r.QID]; dup {
			return fmt.Errorf("%s: two records for %s", dir, r.QID)
		}
		it, ok := items[r.QID]
		if !ok {
			return fmt.Errorf("%s: %s is judged, but its shown answer makes no claims", dir, r.QID)
		}
		if len(r.Claims) != len(it.claims) {
			return fmt.Errorf("%s %s: %d judged claims, but the shown answer has %d", dir, r.QID, len(r.Claims), len(it.claims))
		}
		for i, c := range r.Claims {
			var hs []string
			for _, x := range it.claims[i].Cited {
				hs = append(hs, x.H)
			}
			if c.ID != it.claims[i].ID || c.Text != it.claims[i].Text || !slices.Equal(c.Handles, hs) || len(c.Relevant) != len(hs) {
				return fmt.Errorf("%s %s %s: judged claim differs from the shown answer", dir, r.QID, c.ID)
			}
		}
		recs[r.QID] = r
		return nil
	})
	return recs, items, err
}

// loadJudgeRun reads a judge run after checking it judged the listed generate run with the
// current judge prompt, and that it holds a record for every shown answer that makes claims,
// within scope (nil: every question). Records outside scope aren't counted.
func loadJudgeRun(rl ReportRuns, sys, dir string, scope map[string]bool, dataDir string, sets map[string]*corpus.Set) ([]JScore, error) {
	cfg, err := readJudgeConfig(dir)
	if err != nil {
		return nil, err
	}
	gdir := rl.Answers[sys]
	if cfg.Bench != rl.Bench || cfg.Split != rl.Split || cfg.System != sys || cfg.Answers != filepath.Base(gdir) || cfg.Pass != 1 ||
		cfg.PromptVersion != judge.PromptVersion || cfg.PromptSHA != judge.PromptHash() {
		return nil, fmt.Errorf("%s: config is %s %s %s answers %s pass %d %s %s, but the run list wants %s %s %s answers %s pass 1 %s %s",
			dir, cfg.Bench, cfg.Split, cfg.System, cfg.Answers, cfg.Pass, cfg.PromptVersion, cfg.PromptSHA,
			rl.Bench, rl.Split, sys, filepath.Base(gdir), judge.PromptVersion, judge.PromptHash())
	}
	recs, items, err := judgeRecords(dir, gdir, dataDir, sets)
	if err != nil {
		return nil, err
	}
	var out []JScore
	for _, q := range sortedKeys(items) {
		if scope != nil && !scope[q] {
			continue
		}
		r, ok := recs[q]
		if !ok {
			return nil, fmt.Errorf("%s: no record for %s, which is in the judge's scope", dir, q)
		}
		s := JScore{QID: q}
		for _, c := range r.Claims {
			s.Claims++
			s.Citations += len(c.Relevant)
			if c.Supported {
				s.Supported++
			}
			for _, v := range c.Relevant {
				if v {
					s.Relevant++
				}
			}
		}
		out = append(out, s)
	}
	return out, nil
}

// loadJudgePair compares two judge runs over the same answers whose settings differ only in the
// prompt version (the JSON mode): the answers both judged, their claims, how many claim verdicts
// (supported) agree, their citations, and how many citation verdicts (relevant) agree.
func loadJudgePair(a, b, dataDir string, sets map[string]*corpus.Set) ([5]int, error) {
	var out [5]int
	ca, err := readJudgeConfig(a)
	if err != nil {
		return out, err
	}
	cb, err := readJudgeConfig(b)
	if err != nil {
		return out, err
	}
	same := ca
	same.PromptVersion, same.PromptSHA = cb.PromptVersion, cb.PromptSHA
	if same != cb || ca.PromptVersion == cb.PromptVersion {
		return out, fmt.Errorf("judge repeat %s and %s: settings must differ in the prompt version only", a, b)
	}
	gdir := filepath.Join(filepath.Dir(a), ca.Answers)
	ra, _, err := judgeRecords(a, gdir, dataDir, sets)
	if err != nil {
		return out, err
	}
	rb, _, err := judgeRecords(b, gdir, dataDir, sets)
	if err != nil {
		return out, err
	}
	for _, q := range sortedKeys(rb) {
		x, ok := ra[q]
		if !ok {
			continue
		}
		out[0]++
		for i, c := range rb[q].Claims {
			out[1]++
			if c.Supported == x.Claims[i].Supported {
				out[2]++
			}
			for j, v := range c.Relevant {
				out[3]++
				if v == x.Claims[i].Relevant[j] {
					out[4]++
				}
			}
		}
	}
	return out, nil
}
