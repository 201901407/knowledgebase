package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"time"

	"kb/internal/answer"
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
	system := fs.String("system", "C1", "system id: C1, or B1/B2/B3 (retrieve stage, ADR-0007)")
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

	if isRetrieval(*system) {
		return runRetrieveEval(*system, *bench, *splitName, *chunk, *budget, *limit, *rerankDepth, *dataDir, *splitsDir, *runsDir, inf)
	}

	if *system != "C1" {
		return fmt.Errorf("system %s is not implemented yet", *system)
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
		System: *system, Bench: *bench, Split: *splitName, SplitSHA: splitSHA,
		Provider: *baseURL, Model: *model, PromptVersion: answer.PromptVersion, PromptSHA: answer.PromptHash(),
		Temperature: 0, Seed: 7, MaxCompletionTokens: *maxTok, ReasoningEffort: *effort,
		Tokenizer: textproc.Tokenizer, ChunkTarget: *chunk, EvidenceBudget: *budget,
	}
	ch := systems.NewChunker(*chunk)

	if *dry {
		for _, id := range ids {
			q := set.Question(id)
			if q == nil || len(q.Gold) == 0 {
				continue
			}
			c := answer.Build(systems.GoldPassages(set, q, ch), *budget)
			user := answer.UserMessage(c, q.Text)
			fmt.Printf("=== %s (%s), gold answer %q\n--- system (%d tokens)\n%s\n--- user (%d tokens; evidence %d, truncated %v)\n%s\n",
				q.ID, q.Type, q.Answers[0], textproc.Count(answer.SystemPrompt), answer.SystemPrompt,
				textproc.Count(user), c.EvidenceTokens, c.Truncated, user)
			return nil
		}
		return errors.New("no answerable question in split")
	}

	key := os.Getenv(*keyEnv)
	if key == "" {
		return fmt.Errorf("%s is not set", *keyEnv)
	}
	dir, err := runlog.Dir(*runsDir, *bench, *system, cfg)
	if err != nil {
		return err
	}
	st, err := runlog.Open(dir, "generate")
	if err != nil {
		return err
	}
	defer st.Close()

	c := llm.New(*baseURL, key)
	c.Log = func(f string, a ...any) { fmt.Fprintf(os.Stderr, "  "+f+"\n", a...) }
	var client llm.LLM = c
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	todo := 0
	for _, id := range ids {
		if q := set.Question(id); q != nil && len(q.Gold) > 0 && !st.Done(id) {
			todo++
		}
	}
	fmt.Fprintf(os.Stderr, "%s: %d done, %d to go -> %s\n", *model, st.Len(), todo, dir)

	n := 0
	for _, id := range ids {
		q := set.Question(id)
		if q == nil {
			return fmt.Errorf("split id %s not in dataset", id)
		}
		if len(q.Gold) == 0 || st.Done(id) { // C1 is defined on answerable questions only
			continue
		}
		if *limit > 0 && n >= *limit {
			break
		}
		c := answer.Build(systems.GoldPassages(set, q, ch), *budget)
		resp, err := client.Chat(ctx, llm.Request{
			Model: *model, Temperature: cfg.Temperature, Seed: cfg.Seed,
			MaxCompletionTokens: *maxTok, ReasoningEffort: *effort,
			Messages: []llm.Message{
				{Role: "system", Content: answer.SystemPrompt},
				{Role: "user", Content: answer.UserMessage(c, q.Text)},
			},
		})
		if err != nil {
			if ctx.Err() != nil {
				return errors.New("interrupted; rerun to resume")
			}
			return fmt.Errorf("%s: %w", q.ID, err)
		}
		out := answer.Parse(resp.Content)
		rec := GenRecord{
			QID: q.ID, Context: c, Output: out, Claims: answer.Claims(out.Explanation, c),
			Raw: resp.Content, Usage: resp, At: time.Now().UTC().Format(time.RFC3339),
		}
		if err := st.Append(q.ID, rec); err != nil {
			return err
		}
		n++
		fmt.Fprintf(os.Stderr, "[%d/%d] %s  %q (gold %q)  in=%d out=%d\n", n, todo, q.ID, out.Answer, q.Answers[0], resp.PromptTokens, resp.CompletionTokens)
	}
	return nil
}
