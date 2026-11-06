package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"time"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/kbindex"
	"kb/internal/llm"
	"kb/internal/runlog"
	"kb/internal/systems"
	"kb/internal/textproc"
)

// sParams are the inputs of `kb eval -system S`.
type sParams struct {
	bench, split, model, baseURL, keyEnv, effort string
	chunk, budget, limit, depth, maxTok          int
	dataDir, splitsDir, runsDir                  string
	inf                                          infra
}

// PlanConfig keys S's split stage (ADR-0008 section 1). Every S variant with the same split
// settings reuses one plan directory, so variants never repeat LLM calls (section 7).
type PlanConfig struct {
	Stage               string  `json:"stage"`
	Bench               string  `json:"benchmark"`
	Split               string  `json:"split"`
	SplitSHA            string  `json:"split_ids_sha"`
	Provider            string  `json:"provider_base_url"`
	Model               string  `json:"model"`
	PromptVersion       string  `json:"prompt_version"`
	PromptSHA           string  `json:"prompt_sha"`
	Temperature         float64 `json:"temperature"`
	Seed                int     `json:"seed"`
	MaxCompletionTokens int     `json:"max_completion_tokens"`
	ReasoningEffort     string  `json:"reasoning_effort"`
}

// PlanRecord is one line of plan.jsonl: the raw reply is the record; queries are rebuilt from it.
type PlanRecord struct {
	QID   string       `json:"qid"`
	Raw   string       `json:"raw"`
	Plan  systems.Plan `json:"plan"` // as built when recorded, for inspection
	Usage llm.Response `json:"usage"`
	At    string       `json:"at"`
}

// SQueryResult is one of S's searches for a question.
type SQueryResult struct {
	systems.Query
	systems.Result
}

// SRecord is one line of S's retrieve.jsonl (ADR-0007 section 6, ADR-0008 sections 2-3).
type SRecord struct {
	QID             string         `json:"qid"`
	Plan            systems.Plan   `json:"plan"`
	Queries         []SQueryResult `json:"queries"`
	Ranked          []string       `json:"ranked"` // round-robin order, before the budget
	Context         answer.Context `json:"context"`
	RerankTruncated int            `json:"rerank_truncated"`
	Reranked        int            `json:"reranked"`
	At              string         `json:"at"`
}

// runSEval runs S's split and retrieve stages and returns the retrieve run directory and index.
func runSEval(p sParams) (string, *kbindex.Index, error) {
	set, err := loadSet(p.dataDir, p.bench, p.split)
	if err != nil {
		return "", nil, err
	}
	ids, splitSHA, err := readSplit(p.splitsDir, p.bench, p.split)
	if err != nil {
		return "", nil, err
	}
	var qs []*corpus.Question
	for _, id := range ids {
		q := set.Question(id)
		if q == nil {
			return "", nil, fmt.Errorf("split id %s not in dataset", id)
		}
		qs = append(qs, q)
	}
	pcfg := PlanConfig{
		Stage: "plan", Bench: p.bench, Split: p.split, SplitSHA: splitSHA, Provider: p.baseURL, Model: p.model,
		PromptVersion: systems.SplitPromptVersion, PromptSHA: systems.SplitPromptHash(),
		Temperature: 0, Seed: 7, MaxCompletionTokens: p.maxTok, ReasoningEffort: p.effort,
	}
	planDir, err := runlog.Dir(p.runsDir, p.bench, "plan", pcfg)
	if err != nil {
		return "", nil, err
	}
	if err := planStage(p, pcfg, planDir, qs); err != nil {
		return "", nil, err
	}
	raw := map[string]string{}
	if err := runlog.Read(planDir, "plan", func(line []byte) error {
		var r PlanRecord
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		raw[r.QID] = r.Raw
		return nil
	}); err != nil {
		return "", nil, err
	}

	drv, es, err := p.inf.start()
	if err != nil {
		return "", nil, err
	}
	defer drv.Close()
	ixSet, err := indexSet(p.dataDir, p.bench)
	if err != nil {
		return "", nil, err
	}
	ix, err := kbindex.Prepare(ixSet, p.bench, corpusFile(p.dataDir, p.bench), p.chunk, drv, es, p.runsDir, false, logf)
	if err != nil {
		return "", nil, err
	}
	cfg := RetrieveConfig{
		System: "S", Bench: p.bench, Split: p.split, SplitSHA: splitSHA, Index: ix.Name,
		ChunkTarget: p.chunk, EvidenceBudget: p.budget, Tokenizer: textproc.Tokenizer,
		Embedder: drv.Info.Models["embedder"], Reranker: drv.Info.Models["reranker"],
		Versions: drv.Info.Versions, Device: drv.Info.Device, QueryInstruction: systems.QueryInstruction,
		BM25:            "match on searchable text; english analyser; k1=1.2 b=0.75 (defaults)",
		Dense:           "exact knn_score cosinesimil over every chunk vector",
		FirstStageDepth: systems.FirstStageDepth, Fusion: "reciprocal rank fusion in Go",
		RRFK: systems.RRFK, RerankDepth: p.depth,
		Assembly: "round-robin over per-query reranked lists (needs, rule need, original last); skip repeats and chunks that don't fit; continue",
		Plan:     filepath.Base(planDir), PlanRules: systems.PlanRulesVersion,
	}
	dir, err := runlog.Dir(p.runsDir, p.bench, "S", cfg)
	if err != nil {
		return "", nil, err
	}
	st, err := runlog.Open(dir, "retrieve")
	if err != nil {
		return "", nil, err
	}
	defer st.Close()

	// Rebuild every plan from its raw reply, then embed all queries in one batch.
	var todo []*corpus.Question
	plans := map[string]systems.Plan{}
	var texts []string
	for _, q := range qs {
		if st.Done(q.ID) || (p.limit > 0 && len(todo) >= p.limit) {
			continue
		}
		todo = append(todo, q)
		pl := systems.BuildPlan(q.Text, raw[q.ID])
		plans[q.ID] = pl
		for _, qu := range pl.Queries {
			texts = append(texts, systems.QueryInstruction+qu.Text)
		}
	}
	fmt.Fprintf(os.Stderr, "S %s %s chunk=%d d=%d: %d done, %d to go (%d queries) -> %s\n",
		p.bench, p.split, p.chunk, p.depth, st.Len(), len(todo), len(texts), dir)
	vecs, trunc, err := drv.Embed(texts)
	if err != nil {
		return "", nil, err
	}
	if trunc > 0 {
		return "", nil, fmt.Errorf("%d queries exceed the embedder's input limit", trunc)
	}

	r := &systems.Retriever{System: "B3", RerankDepth: p.depth, Index: ix, ES: es, Rer: drv} // B3's pipeline per query
	v := 0
	for i, q := range todo {
		rec := SRecord{QID: q.ID, Plan: plans[q.ID]}
		var lists [][]string
		for _, qu := range rec.Plan.Queries {
			res, err := r.Retrieve(qu.Text, vecs[v]) // reranked against this query (ADR-0008 section 2)
			v++
			if err != nil {
				return "", nil, fmt.Errorf("%s: %w", q.ID, err)
			}
			rec.Queries = append(rec.Queries, SQueryResult{qu, res})
			rec.RerankTruncated += res.RerankTruncated
			rec.Reranked += len(res.Ranked)
			lists = append(lists, res.Ranked)
		}
		rec.Ranked = systems.RoundRobin(lists)
		ps := make([]answer.Passage, len(rec.Ranked))
		for j, id := range rec.Ranked {
			if ps[j], err = ix.Passage(id); err != nil {
				return "", nil, err
			}
		}
		rec.Context = answer.Build(ps, p.budget)
		rec.At = time.Now().UTC().Format(time.RFC3339)
		if err := st.Append(q.ID, rec); err != nil {
			return "", nil, err
		}
		if (i+1)%25 == 0 || i+1 == len(todo) {
			fmt.Fprintf(os.Stderr, "  [%d/%d]\n", i+1, len(todo))
		}
	}
	return dir, ix, nil
}

// planStage records one split reply per question (resumable; ADR-0004 section 4).
func planStage(p sParams, cfg PlanConfig, dir string, qs []*corpus.Question) error {
	st, err := runlog.Open(dir, "plan")
	if err != nil {
		return err
	}
	defer st.Close()
	var todo []*corpus.Question
	for _, q := range qs {
		if !st.Done(q.ID) {
			todo = append(todo, q)
		}
	}
	fmt.Fprintf(os.Stderr, "plan %s %s: %d done, %d to go -> %s\n", p.bench, p.split, st.Len(), len(todo), dir)
	if len(todo) == 0 {
		return nil
	}
	key := os.Getenv(p.keyEnv)
	if key == "" {
		return fmt.Errorf("%s is not set", p.keyEnv)
	}
	c := llm.New(p.baseURL, key)
	c.Log = func(f string, a ...any) { fmt.Fprintf(os.Stderr, "  "+f+"\n", a...) }
	var client llm.LLM = c
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	fallbacks := 0
	for i, q := range todo {
		resp, err := client.Chat(ctx, llm.Request{
			Model: p.model, Temperature: cfg.Temperature, Seed: cfg.Seed,
			MaxCompletionTokens: p.maxTok, ReasoningEffort: p.effort,
			Messages: []llm.Message{{Role: "system", Content: systems.SplitPrompt}, {Role: "user", Content: q.Text}},
		})
		if err != nil {
			if ctx.Err() != nil {
				return errors.New("interrupted; rerun to resume")
			}
			return fmt.Errorf("%s: %w", q.ID, err)
		}
		pl := systems.BuildPlan(q.Text, resp.Content)
		if pl.Fallback {
			fallbacks++
		}
		if err := st.Append(q.ID, PlanRecord{QID: q.ID, Raw: resp.Content, Plan: pl, Usage: resp, At: time.Now().UTC().Format(time.RFC3339)}); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "[%d/%d] %s queries=%d fallback=%v\n", i+1, len(todo), q.ID, len(pl.Queries), pl.Fallback)
	}
	if fallbacks > 0 {
		fmt.Fprintf(os.Stderr, "plan: %d of %d replies were unusable and fell back to the original question\n", fallbacks, len(todo))
	}
	return nil
}
