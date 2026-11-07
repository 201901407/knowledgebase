package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"time"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/kbindex"
	"kb/internal/llm"
	"kb/internal/runlog"
	"kb/internal/systems"
	"kb/internal/textproc"
)

// RunConfig holds everything that can change a result; its hash names the run directory
// (ADR-0004 section 4).
type RunConfig struct {
	System              string  `json:"system"`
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
	Tokenizer           string  `json:"tokenizer"`
	ChunkTarget         int     `json:"chunk_target_tokens"`
	EvidenceBudget      int     `json:"evidence_budget_tokens"`
	Retrieve            string  `json:"retrieve,omitempty"` // B3 and S: the retrieve run answered (ADR-0004 section 4)
}

// GenRecord is one line of generate.jsonl.
type GenRecord struct {
	QID     string         `json:"qid"`
	Context answer.Context `json:"context"`
	Output  answer.Output  `json:"output"`
	Claims  []answer.Claim `json:"claims"`
	Raw     string         `json:"raw"`
	Usage   llm.Response   `json:"usage"`
	At      string         `json:"at"`
}

func newFlags(name string) *flag.FlagSet { return flag.NewFlagSet(name, flag.ExitOnError) }

func runEval(args []string) error {
	fs := newFlags("eval")
	bench := fs.String("bench", "mhr", "benchmark: mhr or musique")
	splitName := fs.String("split", "tuning", "split: tuning or eval")
	system := fs.String("system", "C1", "system id: C1, B1/B2/B3 (ADR-0007) or S (ADR-0008); B and S run the retrieve stage")
	gen := fs.Bool("generate", false, "B3 and S: answer the retrieved contexts after the retrieve stage")
	ablation := fs.String("ablation", "", "S only: remove one part of S, one of "+strings.Join(systems.Ablations, ", ")+" (ADR-0008 section 7)")
	model := fs.String("model", "openai/gpt-oss-20b", "generator model id")
	baseURL := fs.String("base-url", "https://api.groq.com/openai/v1", "OpenAI-compatible endpoint")
	keyEnv := fs.String("key-env", "GROQ_API_KEY", "environment variable holding the API key")
	effort := fs.String("reasoning-effort", "low", "reasoning effort (empty to omit)")
	maxTok := fs.Int("max-tokens", 1024, "max completion tokens, reasoning included")
	chunk := fs.Int("chunk", 256, "chunk target size in tokens")
	budget := fs.Int("budget", 2048, "evidence token budget (ADR-0005)")
	limit := fs.Int("limit", 0, "stop after this many new questions (0 = all)")
	dry := fs.Bool("dry-run", false, "print the first prompt and context stats; no API calls")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	splitsDir := fs.String("splits", "data/splits", "id list directory")
	runsDir := fs.String("runs", "runs", "run output directory")
	inf := addInfra(fs)
	rerankDepth := fs.Int("rerank-depth", systems.RerankDepth, "B3: fused candidates reranked (ADR-0007 section 3)")
	fs.Parse(args)

	if *gen && *system != "B3" && *system != "S" {
		return errors.New("-generate applies to B3 and S; B1 and B2 are retrieval-only (ADR-0005 section 4)")
	}
	if *ablation != "" && (*system != "S" || !slices.Contains(systems.Ablations, *ablation)) {
		return fmt.Errorf("-ablation needs -system S and one of %s", strings.Join(systems.Ablations, ", "))
	}
	sysID := *system
	if *ablation != "" {
		sysID = "S-" + *ablation
	}
	var rdir string
	var ix *kbindex.Index
	var err error
	switch {
	case *system == "S":
		rdir, ix, err = runSEval(sParams{bench: *bench, split: *splitName, model: *model, baseURL: *baseURL, keyEnv: *keyEnv,
			effort: *effort, chunk: *chunk, budget: *budget, limit: *limit, depth: *rerankDepth, maxTok: *maxTok, ablation: *ablation,
			dataDir: *dataDir, splitsDir: *splitsDir, runsDir: *runsDir, inf: inf})
	case *system == "B0": // closed book: no retrieval (ADR-0003 section 2.1)
	case isRetrieval(*system):
		rdir, ix, err = runRetrieveEval(*system, *bench, *splitName, *chunk, *budget, *limit, *rerankDepth, *dataDir, *splitsDir, *runsDir, inf)
	case *system != "C1":
		return fmt.Errorf("system %s is not implemented yet", *system)
	}
	if *gen && *system == "B0" {
		return errors.New("B0 generates without -generate")
	}
	if err != nil || (rdir != "" && !*gen) {
		return err
	}

	set, err := loadSet(*dataDir, *bench, *splitName)
	if err != nil {
		return err
	}
	ids, splitSHA, err := readSplit(*splitsDir, *bench, *splitName)
	if err != nil {
		return err
	}
	cfg := RunConfig{
		System: sysID, Bench: *bench, Split: *splitName, SplitSHA: splitSHA,
		Provider: *baseURL, Model: *model, PromptVersion: answer.PromptVersion, PromptSHA: answer.PromptHash(),
		Temperature: 0, Seed: 7, MaxCompletionTokens: *maxTok, ReasoningEffort: *effort,
		Tokenizer: textproc.Tokenizer, ChunkTarget: *chunk, EvidenceBudget: *budget,
	}
	var items []genItem
	if *system == "B0" { // every question, no evidence
		cfg.PromptVersion, cfg.PromptSHA, cfg.ChunkTarget, cfg.EvidenceBudget = answer.ClosedPromptVersion, answer.ClosedPromptHash(), 0, 0
		for _, id := range ids {
			q := set.Question(id)
			if q == nil {
				return fmt.Errorf("split id %s not in dataset", id)
			}
			items = append(items, genItem{q: q})
		}
	} else if rdir == "" { // C1: the gold passages; defined on answerable questions only
		ch := systems.NewChunker(*chunk)
		for _, id := range ids {
			q := set.Question(id)
			if q == nil {
				return fmt.Errorf("split id %s not in dataset", id)
			}
			if len(q.Gold) > 0 {
				items = append(items, genItem{q, answer.Build(systems.GoldPassages(set, q, ch), *budget)})
			}
		}
	} else {
		cfg.Retrieve = filepath.Base(rdir)
		if items, err = retrievedContexts(rdir, ix, set, ids, *budget); err != nil {
			return err
		}
	}

	if *dry {
		if len(items) == 0 {
			return errors.New("no question to answer in split")
		}
		it := items[0]
		sys, user := prompts(cfg, it)
		fmt.Printf("=== %s (%s), gold answer %q\n--- system (%d tokens)\n%s\n--- user (%d tokens; evidence %d, truncated %v)\n%s\n",
			it.q.ID, it.q.Type, gold(it.q), textproc.Count(sys), sys,
			textproc.Count(user), it.c.EvidenceTokens, it.c.Truncated, user)
		return nil
	}
	return generateStage(cfg, *keyEnv, *runsDir, items, *limit)
}

// prompts returns the system and user messages for one question: the closed-book prompt for
// B0, the evidence prompt for every other system.
func prompts(cfg RunConfig, it genItem) (system, user string) {
	if cfg.PromptVersion == answer.ClosedPromptVersion {
		return answer.ClosedSystemPrompt, "Question: " + it.q.Text
	}
	return answer.SystemPrompt, answer.UserMessage(it.c, it.q.Text)
}

// genItem is one question and the context it is answered from.
type genItem struct {
	q *corpus.Question
	c answer.Context
}

func gold(q *corpus.Question) string {
	if len(q.Answers) == 0 {
		return ""
	}
	return q.Answers[0]
}

// retrievedContexts rebuilds each recorded context from its ranked list with the same
// answer.Build call the retrieve stage made, and stops if one differs from the record, so the
// generator reads exactly the context the context metrics scored (ADR-0004 section 4).
// Every question with a retrieve record is answered, null queries included (ADR-0003 section 3.2).
func retrievedContexts(dir string, ix *kbindex.Index, set *corpus.Set, ids []string, budget int) ([]genItem, error) {
	ctxs := map[string]answer.Context{}
	err := runlog.Read(dir, "retrieve", func(line []byte) error {
		var r struct {
			QID     string         `json:"qid"`
			Ranked  []string       `json:"ranked"`
			Context answer.Context `json:"context"`
		}
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		ps := make([]answer.Passage, len(r.Ranked))
		for i, id := range r.Ranked {
			var err error
			if ps[i], err = ix.Passage(id); err != nil {
				return err
			}
		}
		c := answer.Build(ps, budget)
		if !reflect.DeepEqual(c.ChunkIDs, r.Context.ChunkIDs) || !reflect.DeepEqual(c.Handles, r.Context.Handles) ||
			c.EvidenceTokens != r.Context.EvidenceTokens || c.Truncated != r.Context.Truncated {
			return fmt.Errorf("%s: rebuilt context differs from the recorded one in %s", r.QID, dir)
		}
		ctxs[r.QID] = c
		return nil
	})
	if err != nil {
		return nil, err
	}
	var items []genItem
	for _, id := range ids {
		if c, ok := ctxs[id]; ok {
			items = append(items, genItem{set.Question(id), c})
		}
	}
	return items, nil
}

// generateStage answers each item with the shared generator, prompt and decoding settings
// (ADR-0003 section 2.3) and records the raw reply; answered questions are skipped on rerun.
func generateStage(cfg RunConfig, keyEnv, runsDir string, items []genItem, limit int) error {
	dir, err := runlog.Dir(runsDir, cfg.Bench, cfg.System, cfg)
	if err != nil {
		return err
	}
	st, err := runlog.Open(dir, "generate")
	if err != nil {
		return err
	}
	defer st.Close()
	var todo []genItem
	for _, it := range items {
		if !st.Done(it.q.ID) && (limit == 0 || len(todo) < limit) {
			todo = append(todo, it)
		}
	}
	fmt.Fprintf(os.Stderr, "generate %s %s: %d done, %d to go -> %s\n", cfg.System, cfg.Model, st.Len(), len(todo), dir)
	if len(todo) == 0 {
		return nil
	}
	key := os.Getenv(keyEnv)
	if key == "" {
		return fmt.Errorf("%s is not set", keyEnv)
	}
	c := llm.New(cfg.Provider, key)
	c.Log = func(f string, a ...any) { fmt.Fprintf(os.Stderr, "  "+f+"\n", a...) }
	var client llm.LLM = c
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	for i, it := range todo {
		sys, user := prompts(cfg, it)
		resp, err := client.Chat(ctx, llm.Request{
			Model: cfg.Model, Temperature: cfg.Temperature, Seed: cfg.Seed,
			MaxCompletionTokens: cfg.MaxCompletionTokens, ReasoningEffort: cfg.ReasoningEffort,
			Messages: []llm.Message{
				{Role: "system", Content: sys},
				{Role: "user", Content: user},
			},
		})
		if err != nil {
			if ctx.Err() != nil {
				return errors.New("interrupted; rerun to resume")
			}
			return fmt.Errorf("%s: %w", it.q.ID, err)
		}
		out := answer.Parse(resp.Content)
		rec := GenRecord{
			QID: it.q.ID, Context: it.c, Output: out, Claims: answer.Claims(out.Explanation, it.c),
			Raw: resp.Content, Usage: resp, At: time.Now().UTC().Format(time.RFC3339),
		}
		if err := st.Append(it.q.ID, rec); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "[%d/%d] %s  %q (gold %q)  in=%d out=%d\n", i+1, len(todo), it.q.ID, out.Answer, gold(it.q), resp.PromptTokens, resp.CompletionTokens)
	}
	return nil
}
