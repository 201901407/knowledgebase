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
	"unicode/utf8"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/judge"
	"kb/internal/llm"
	"kb/internal/runlog"
	"kb/internal/textproc"
)

// JudgeConfig holds everything that can change a verdict; its hash names the judge directory
// (ADR-0004 section 4: a stage with its own settings gets its own directory).
type JudgeConfig struct {
	System              string  `json:"system"` // the judged system
	Bench               string  `json:"benchmark"`
	Split               string  `json:"split"`
	Provider            string  `json:"provider_base_url"`
	Model               string  `json:"model"`
	PromptVersion       string  `json:"prompt_version"`
	PromptSHA           string  `json:"prompt_sha"`
	Temperature         float64 `json:"temperature"`
	TopP                float64 `json:"top_p"`
	ReasoningEffort     string  `json:"reasoning_effort"`
	ReasoningFormat     string  `json:"reasoning_format"`
	MaxCompletionTokens int     `json:"max_completion_tokens"`
	Schema              bool    `json:"json_schema"` // the reply must match judge's JSON schema
	Answers             string  `json:"answers"`     // the generate run judged
	Pass                int     `json:"pass"`        // 1; 2 for the run-to-run agreement pass (ADR-0003 section 3.4)
}

// JudgedClaim is one shown sentence and its verdict.
type JudgedClaim struct {
	ID        string   `json:"id"`
	Text      string   `json:"text"`
	Handles   []string `json:"handles"`
	Supported bool     `json:"supported"`
	Relevant  []bool   `json:"relevant"` // per handle
}

// JudgeRecord is one line of judge.jsonl.
type JudgeRecord struct {
	QID      string        `json:"qid"`
	Claims   []JudgedClaim `json:"claims"`
	Raw      string        `json:"raw"`
	Attempts int           `json:"attempts"` // replies tried; only the valid one is kept
	Usage    llm.Response  `json:"usage"`
	At       string        `json:"at"`
}

type judgeItem struct {
	qid    string
	claims []judge.Claim
}

// judgeItems rebuilds each shown answer from its raw reply, as scoring does, and turns its
// sentences into claims with their cited sentences; abstentions make no claims (ADR-0003 3.6).
func judgeItems(gdir string, gcfg RunConfig, set *corpus.Set) ([]judgeItem, error) {
	chunks := map[string][]textproc.Chunk{}
	passage := func(d *corpus.Document, loc answer.Loc) string {
		ch, ok := chunks[d.ID]
		if !ok {
			ch = textproc.ChunkDoc(d.ID, d.Text, gcfg.ChunkTarget)
			chunks[d.ID] = ch
		}
		for _, c := range ch {
			s := utf8.RuneCountInString(d.Text[:c.Start])
			if e := s + utf8.RuneCountInString(d.Text[c.Start:c.End]); s <= loc.Start && loc.End <= e {
				return d.Text[c.Start:c.End]
			}
		}
		return ""
	}
	var items []judgeItem
	err := runlog.Read(gdir, "generate", func(line []byte) error {
		var r GenRecord
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		out := answer.Parse(r.Raw)
		shown, kept, _ := answer.Shown(out, answer.Claims(out.Explanation, r.Context))
		if answer.IsAbstention(shown.Answer) {
			return nil
		}
		it := judgeItem{qid: r.QID}
		for i, c := range kept {
			jc := judge.Claim{ID: fmt.Sprintf("C%d", i+1), Text: answer.StripHandles(c.Text)}
			seen := map[string]bool{}
			for _, ct := range c.Citations {
				if seen[ct.H] {
					continue
				}
				seen[ct.H] = true
				d := set.Docs[ct.DocID]
				if d == nil {
					return fmt.Errorf("%s: cited document %s not in the corpus", r.QID, ct.DocID)
				}
				rs := []rune(d.Text)
				p := passage(d, ct.Loc)
				if p == "" {
					return fmt.Errorf("%s: no chunk holds %s", r.QID, ct.H)
				}
				jc.Cited = append(jc.Cited, judge.Cited{H: ct.H, Header: d.Header(), Sentence: string(rs[ct.Start:ct.End]), Passage: p})
			}
			it.claims = append(it.claims, jc)
		}
		items = append(items, it)
		return nil
	})
	return items, err
}

func runJudge(args []string) error {
	fs := newFlags("judge")
	answers := fs.String("answers", "", "generate run directory to judge")
	model := fs.String("model", "qwen/qwen3.8-27b", "judge model id (ADR-0005 section 3)")
	baseURL := fs.String("base-url", "https://api.groq.com/openai/v1", "OpenAI-compatible endpoint")
	keyEnv := fs.String("key-env", "GROQ_API_KEY", "environment variable holding the API key")
	effort := fs.String("reasoning-effort", "low", "reasoning effort")
	reasonFmt := fs.String("reasoning-format", "hidden", "reasoning format; hidden keeps the reasoning out of the reply")
	topP := fs.Float64("top-p", 0.95, "nucleus sampling; the model provider's recommended value")
	maxTok := fs.Int("max-tokens", 8192, "max completion tokens, reasoning included")
	schema := fs.Bool("schema", true, "require the reply to match the JSON schema")
	pass := fs.Int("pass", 1, "1, or 2 for the run-to-run agreement pass")
	limit := fs.Int("limit", 0, "stop after this many new answers (0 = all)")
	dryRun := fs.Bool("dry-run", false, "print the first judge prompt; no API calls")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	runsDir := fs.String("runs", "runs", "run output directory")
	fs.Parse(args)
	if *answers == "" {
		return fmt.Errorf("usage: kb judge -answers runs/<benchmark>/<system>-<hash> [flags]")
	}
	var gcfg RunConfig
	b, err := os.ReadFile(filepath.Join(*answers, "config.json"))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, &gcfg); err != nil {
		return err
	}
	set, err := loadSet(*dataDir, gcfg.Bench, gcfg.Split)
	if err != nil {
		return err
	}
	items, err := judgeItems(*answers, gcfg, set)
	if err != nil {
		return err
	}
	cfg := JudgeConfig{
		System: gcfg.System, Bench: gcfg.Bench, Split: gcfg.Split, Provider: *baseURL, Model: *model,
		PromptVersion: judge.PromptVersion, PromptSHA: judge.PromptHash(), Temperature: 1.0, TopP: *topP,
		ReasoningEffort: *effort, ReasoningFormat: *reasonFmt, MaxCompletionTokens: *maxTok, Schema: *schema, Answers: filepath.Base(*answers), Pass: *pass,
	}
	if *dryRun {
		if len(items) == 0 {
			return fmt.Errorf("%s: no answers make claims", *answers)
		}
		fmt.Printf("=== %s (%d answers make claims)\n--- system\n%s\n--- user\n%s", items[0].qid, len(items), judge.SystemPrompt, judge.UserMessage(items[0].claims))
		return nil
	}
	dir, err := runlog.Dir(*runsDir, cfg.Bench, "judge-"+cfg.System, cfg)
	if err != nil {
		return err
	}
	st, err := runlog.Open(dir, "judge")
	if err != nil {
		return err
	}
	defer st.Close()
	var todo []judgeItem
	for _, it := range items {
		if !st.Done(it.qid) && (*limit == 0 || len(todo) < *limit) {
			todo = append(todo, it)
		}
	}
	fmt.Fprintf(os.Stderr, "judge %s %s pass %d: %d done, %d to go -> %s\n", cfg.System, cfg.Split, cfg.Pass, st.Len(), len(todo), dir)
	if len(todo) == 0 {
		return nil
	}
	key := os.Getenv(*keyEnv)
	if key == "" {
		return fmt.Errorf("%s is not set", *keyEnv)
	}
	c := llm.New(cfg.Provider, key)
	c.Log = func(f string, a ...any) { fmt.Fprintf(os.Stderr, "  "+f+"\n", a...) }
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	for i, it := range todo {
		req := llm.Request{
			Model: cfg.Model, Temperature: cfg.Temperature, TopP: cfg.TopP, MaxCompletionTokens: cfg.MaxCompletionTokens,
			ReasoningEffort: cfg.ReasoningEffort, ReasoningFormat: cfg.ReasoningFormat,
			Messages: []llm.Message{{Role: "system", Content: judge.SystemPrompt}, {Role: "user", Content: judge.UserMessage(it.claims)}},
		}
		if cfg.Schema {
			req.ResponseFormat = judge.ResponseFormat()
		}
		var rec *JudgeRecord
		for attempt := 1; attempt <= 3 && rec == nil; attempt++ {
			resp, err := c.Chat(ctx, req)
			if err != nil {
				if ctx.Err() != nil {
					return errors.New("interrupted; rerun to resume")
				}
				return fmt.Errorf("%s: %w", it.qid, err)
			}
			vs, ok := judge.Parse(resp.Content, it.claims)
			if !ok {
				fmt.Fprintf(os.Stderr, "  %s: reply doesn't cover every claim and citation (attempt %d); retrying: %.600s\n", it.qid, attempt, resp.Content)
				continue
			}
			rec = &JudgeRecord{QID: it.qid, Raw: resp.Content, Attempts: attempt, Usage: resp, At: time.Now().UTC().Format(time.RFC3339)}
			for k, jc := range it.claims {
				cl := JudgedClaim{ID: jc.ID, Text: jc.Text, Supported: vs[k].Supported, Relevant: vs[k].Relevant}
				for _, s := range jc.Cited {
					cl.Handles = append(cl.Handles, s.H)
				}
				rec.Claims = append(rec.Claims, cl)
			}
		}
		if rec == nil {
			return fmt.Errorf("%s: no valid judge reply in 3 attempts", it.qid)
		}
		if err := st.Append(it.qid, rec); err != nil {
			return err
		}
		sup := 0
		for _, cl := range rec.Claims {
			if cl.Supported {
				sup++
			}
		}
		fmt.Fprintf(os.Stderr, "[%d/%d] %s  %d/%d claims supported  in=%d out=%d\n", i+1, len(todo), it.qid, sup, len(rec.Claims), rec.Usage.PromptTokens, rec.Usage.CompletionTokens)
	}
	return nil
}
