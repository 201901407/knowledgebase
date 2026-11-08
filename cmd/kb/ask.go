package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"time"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/kbindex"
	"kb/internal/llm"
	"kb/internal/models"
	"kb/internal/systems"
)

// Asker answers one question with the context layer, exactly as S runs in the evaluation:
// the same split prompt and rules, per-need retrieval and scoring, round-robin assembly,
// answer prompt and output gate (ADR-0008; ADR-0003 section 3.6). Answer is the single entry
// point an HTTP handler would wrap (ADR-0004 section 7).
type Asker struct {
	Set           *corpus.Set
	Index         *kbindex.Index
	Driver        *models.Driver
	Retriever     *systems.Retriever
	LLM           llm.LLM
	Model, Effort string
	MaxTokens     int
	Budget        int
}

// Asked is one answered question.
type Asked struct {
	Plan    systems.Plan
	Context answer.Context
	Shown   answer.Output  // after the output gate
	Kept    []answer.Claim // the shown sentences, with their valid citations
	Removed int            // sentences the gate removed
	Timing  [3]time.Duration
}

func (a *Asker) chat(ctx context.Context, system, user string) (string, error) {
	resp, err := a.LLM.Chat(ctx, llm.Request{
		Model: a.Model, Temperature: 0, Seed: 7, MaxCompletionTokens: a.MaxTokens, ReasoningEffort: a.Effort,
		Messages: []llm.Message{{Role: "system", Content: system}, {Role: "user", Content: user}},
	})
	return resp.Content, err
}

// Answer splits the question into needs, assembles the context and answers from it.
func (a *Asker) Answer(ctx context.Context, question string) (Asked, error) {
	var r Asked
	t0 := time.Now()
	reply, err := a.chat(ctx, systems.SplitPrompt, question)
	if err != nil {
		return r, fmt.Errorf("split: %w", err)
	}
	r.Plan = systems.BuildPlan(question, reply)

	t1 := time.Now()
	texts := make([]string, len(r.Plan.Queries))
	for i, q := range r.Plan.Queries {
		texts[i] = systems.QueryInstruction + q.Text
	}
	vecs, _, err := a.Driver.Embed(texts)
	if err != nil {
		return r, err
	}
	var qrs []systems.QueryResult
	for i, q := range r.Plan.Queries {
		res, err := a.Retriever.RetrieveAgainst(q.Text, q.Text, vecs[i]) // scored against its own query
		if err != nil {
			return r, err
		}
		qrs = append(qrs, systems.QueryResult{Query: q, Result: res})
	}
	ranked := systems.Assemble("", qrs)
	ps := make([]answer.Passage, len(ranked))
	for i, id := range ranked {
		if ps[i], err = a.Index.Passage(id); err != nil {
			return r, err
		}
	}
	r.Context = answer.Build(ps, a.Budget)

	t2 := time.Now()
	raw, err := a.chat(ctx, answer.SystemPrompt, answer.UserMessage(r.Context, question))
	if err != nil {
		return r, fmt.Errorf("answer: %w", err)
	}
	out := answer.Parse(raw)
	r.Shown, r.Kept, r.Removed = answer.Shown(out, answer.Claims(out.Explanation, r.Context))
	r.Timing = [3]time.Duration{t1.Sub(t0), t2.Sub(t1), time.Since(t2)}
	return r, nil
}

func runAsk(args []string) (err error) {
	fs := newFlags("ask")
	bench := fs.String("bench", "mhr", "benchmark corpus to ask")
	model := fs.String("model", "openai/gpt-oss-20b", "generator model id (ADR-0005)")
	baseURL := fs.String("base-url", "https://api.groq.com/openai/v1", "OpenAI-compatible endpoint")
	keyEnv := fs.String("key-env", "GROQ_API_KEY", "environment variable holding the API key")
	chunk := fs.Int("chunk", 128, "chunk target size in tokens (ADR-0007)")
	budget := fs.Int("budget", 2048, "evidence token budget (ADR-0005)")
	depth := fs.Int("rerank-depth", 20, "candidates reranked per query (ADR-0008 section 2)")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	runsDir := fs.String("runs", "runs", "run output directory (holds the index's stored vectors)")
	inf := addInfra(fs)
	fs.Parse(args)
	question := strings.TrimSpace(strings.Join(fs.Args(), " "))
	if question == "" {
		return errors.New(`usage: kb ask [flags] "<question>"`)
	}
	key := os.Getenv(*keyEnv)
	if key == "" {
		return fmt.Errorf("%s is not set", *keyEnv)
	}

	start := time.Now()
	var diag bytes.Buffer // the driver's load chatter, shown only if something fails
	models.Stderr = &diag
	defer func() {
		if err != nil && diag.Len() > 0 {
			os.Stderr.Write(diag.Bytes())
		}
	}()
	drv, es, err := inf.start()
	if err != nil {
		return err
	}
	defer drv.Close()
	set, err := indexSet(*dataDir, *bench)
	if err != nil {
		return err
	}
	ix, err := kbindex.Prepare(set, *bench, corpusFile(*dataDir, *bench), *chunk, drv, es, *runsDir, false, logf)
	if err != nil {
		return err
	}
	c := llm.New(*baseURL, key)
	c.Log = func(f string, a ...any) { fmt.Fprintf(os.Stderr, "  "+f+"\n", a...) }
	a := &Asker{Set: set, Index: ix, Driver: drv, LLM: c, Model: *model, Effort: "low", MaxTokens: 1024, Budget: *budget,
		Retriever: &systems.Retriever{System: "B3", RerankDepth: *depth, Index: ix, ES: es, Rer: drv}}
	loaded := time.Since(start)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	r, err := a.Answer(ctx, question)
	if err != nil {
		return err
	}
	printAsked(set, question, r)
	fmt.Fprintf(os.Stderr, "\n%d documents, %d evidence tokens in context; models loaded in %.1fs; split %.1fs, retrieval %.1fs, answer %.1fs\n",
		docsIn(r.Context), r.Context.EvidenceTokens, loaded.Seconds(), r.Timing[0].Seconds(), r.Timing[1].Seconds(), r.Timing[2].Seconds())
	return nil
}

func docsIn(c answer.Context) int {
	seen := map[string]bool{}
	for _, h := range c.Handles {
		seen[h.DocID] = true
	}
	return len(seen)
}

// printAsked prints the shown answer, each shown sentence with its numbered sources, and every
// source's document, exact character span and sentence text.
func printAsked(set *corpus.Set, question string, r Asked) {
	fmt.Printf("Question: %s\n\nSearches:\n", question)
	for _, q := range r.Plan.Queries {
		fmt.Printf("  - %s (%s)\n", q.Text, q.Kind)
	}
	if r.Plan.Fallback {
		fmt.Println("  (the split was unusable, so only the question itself was searched)")
	}
	fmt.Printf("\nAnswer: %s\n", r.Shown.Answer)
	if answer.IsAbstention(r.Shown.Answer) {
		fmt.Println("\n  The evidence found doesn't answer the question, so no claim is made.")
		if r.Removed > 0 {
			fmt.Printf("  (%d unsourced sentence(s) removed: no claim could be traced to a source)\n", r.Removed)
		}
		return
	}
	if len(r.Kept) == 0 {
		if r.Removed > 0 {
			fmt.Printf("\n(%d unsourced sentence(s) removed: no claim could be traced to a source)\n", r.Removed)
		}
		return
	}
	num := map[answer.Loc]int{}
	var order []answer.Loc
	fmt.Println()
	for _, c := range r.Kept {
		var refs []string
		for _, ct := range c.Citations {
			if !ct.Valid {
				continue
			}
			if num[ct.Loc] == 0 {
				order = append(order, ct.Loc)
				num[ct.Loc] = len(order)
			}
			refs = append(refs, fmt.Sprint(num[ct.Loc]))
		}
		fmt.Printf("  %s [%s]\n", answer.StripHandles(c.Text), strings.Join(refs, ", "))
	}
	if r.Removed > 0 {
		fmt.Printf("  (%d unsourced sentence(s) removed before showing)\n", r.Removed)
	}
	fmt.Println("\nSources:")
	for i, l := range order {
		d := set.Docs[l.DocID]
		text := []rune(d.Text)
		fmt.Printf("  [%d] %s\n      %s, characters %d-%d\n      \"%s\"\n", i+1, d.Header(), l.DocID, l.Start, l.End,
			strings.Join(strings.Fields(string(text[l.Start:l.End])), " "))
	}
}
