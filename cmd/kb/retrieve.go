package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/kbindex"
	"kb/internal/metrics"
	"kb/internal/models"
	"kb/internal/runlog"
	"kb/internal/search"
	"kb/internal/systems"
	"kb/internal/textproc"
)

// infra holds the flags shared by commands that use the index and the model driver.
type infra struct {
	opensearch, python, driver, models, reranker *string
}

func addInfra(fs *flag.FlagSet) infra {
	return infra{
		opensearch: fs.String("opensearch", "http://127.0.0.1:9200", "OpenSearch URL"),
		python:     fs.String("python", ".venv/bin/python", "Python for the model driver"),
		driver:     fs.String("driver", "driver/driver.py", "model driver script"),
		models:     fs.String("models", "data/models", "model files directory"),
		reranker:   fs.String("reranker", "BAAI_bge-reranker-large", "reranker directory under -models (ADR-0007 section 7)"),
	}
}

func (f infra) start() (*models.Driver, *search.Client, error) {
	drv, err := models.Start(*f.python, *f.driver, *f.models, *f.reranker)
	if err != nil {
		return nil, nil, err
	}
	fmt.Fprintf(os.Stderr, "model driver: %s, %s on %s\n", drv.Info.Models["embedder"], drv.Info.Models["reranker"], drv.Info.Device)
	return drv, search.New(*f.opensearch), nil
}

func logf(f string, a ...any) { fmt.Fprintf(os.Stderr, f+"\n", a...) }

// corpusFile is the file an index's documents come from (ADR-0006 section 5).
func corpusFile(dataDir, bench string) string {
	if bench == "mhr" {
		return filepath.Join(dataDir, "multihop_rag", "corpus.json")
	}
	return filepath.Join(dataDir, "musique", "data", "musique_ans_v1.0_dev.jsonl")
}

// indexSet loads the documents an index holds: all of MultiHop-RAG, or the MuSiQue dev pool
// (MuSiQue is eval-only for retrieval, ADR-0006 section 6).
func indexSet(dataDir, bench string) (*corpus.Set, error) {
	return loadSet(dataDir, bench, "eval")
}

func runIngest(args []string) error {
	fs := newFlags("ingest")
	bench := fs.String("bench", "mhr", "benchmark: mhr or musique")
	chunks := fs.String("chunks", "128,256,320", "comma-separated chunk targets (ADR-0006 grid)")
	dataDir := fs.String("data", "data/raw", "raw dataset directory")
	runsDir := fs.String("runs", "runs", "where index builds are recorded")
	inf := addInfra(fs)
	fs.Parse(args)

	set, err := indexSet(*dataDir, *bench)
	if err != nil {
		return err
	}
	drv, es, err := inf.start()
	if err != nil {
		return err
	}
	defer drv.Close()
	for _, s := range strings.Split(*chunks, ",") {
		target, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			return err
		}
		t0 := time.Now()
		ix, err := kbindex.Prepare(set, *bench, corpusFile(*dataDir, *bench), target, drv, es, *runsDir, true, logf)
		if err != nil {
			return err
		}
		fmt.Printf("%-8s target=%-4d chunks=%-6d index=%s  (%s)\n", *bench, target, len(ix.IDs), ix.Name, time.Since(t0).Round(time.Second))
	}
	return nil
}

// RetrieveConfig holds everything that can change a B1–B3 retrieval result (ADR-0007 section 6).
type RetrieveConfig struct {
	System           string            `json:"system"`
	Bench            string            `json:"benchmark"`
	Split            string            `json:"split"`
	SplitSHA         string            `json:"split_ids_sha"`
	Index            string            `json:"index"`
	ChunkTarget      int               `json:"chunk_target_tokens"`
	EvidenceBudget   int               `json:"evidence_budget_tokens"`
	Tokenizer        string            `json:"tokenizer"`
	Embedder         string            `json:"embedder"`
	Reranker         string            `json:"reranker,omitempty"` // B3 only
	Versions         map[string]string `json:"versions"`
	Device           string            `json:"device"`
	QueryInstruction string            `json:"query_instruction"`
	BM25             string            `json:"bm25"`
	Dense            string            `json:"dense"`
	FirstStageDepth  int               `json:"first_stage_depth"`
	Fusion           string            `json:"fusion,omitempty"`       // B3 only
	RRFK             int               `json:"rrf_k,omitempty"`        // B3 only
	RerankDepth      int               `json:"rerank_depth,omitempty"` // B3 only
	Assembly         string            `json:"assembly"`
	ContextFormat    string            `json:"context_format,omitempty"` // answer.ContextFormat; absent in v1 runs
	Plan             string            `json:"plan,omitempty"`           // S only: its split stage directory
	PlanRules        string            `json:"plan_rules,omitempty"`     // S only: systems.PlanRulesVersion
}

// RetrieveRecord is one line of retrieve.jsonl.
type RetrieveRecord struct {
	QID string `json:"qid"`
	systems.Result
	Context answer.Context `json:"context"`
	At      string         `json:"at"`
}

func isRetrieval(system string) bool { return system == "B1" || system == "B2" || system == "B3" }

// runRetrieveEval runs a B system's retrieve stage and returns its run directory and index.
func runRetrieveEval(system, bench, splitName string, chunk, budget, limit, rerankDepth int, dataDir, splitsDir, runsDir string, inf infra) (string, *kbindex.Index, error) {
	set, err := loadSet(dataDir, bench, splitName)
	if err != nil {
		return "", nil, err
	}
	ids, splitSHA, err := readSplit(splitsDir, bench, splitName)
	if err != nil {
		return "", nil, err
	}
	drv, es, err := inf.start()
	if err != nil {
		return "", nil, err
	}
	defer drv.Close()
	ixSet, err := indexSet(dataDir, bench)
	if err != nil {
		return "", nil, err
	}
	ix, err := kbindex.Prepare(ixSet, bench, corpusFile(dataDir, bench), chunk, drv, es, runsDir, false, logf)
	if err != nil {
		return "", nil, err
	}
	cfg := RetrieveConfig{
		System: system, Bench: bench, Split: splitName, SplitSHA: splitSHA, Index: ix.Name,
		ChunkTarget: chunk, EvidenceBudget: budget, Tokenizer: textproc.Tokenizer,
		Embedder: drv.Info.Models["embedder"], Reranker: drv.Info.Models["reranker"],
		Versions: drv.Info.Versions, Device: drv.Info.Device, QueryInstruction: systems.QueryInstruction,
		BM25:            "match on searchable text; english analyser; k1=1.2 b=0.75 (defaults)",
		Dense:           "exact knn_score cosinesimil over every chunk vector",
		FirstStageDepth: systems.FirstStageDepth, Fusion: "reciprocal rank fusion in Go",
		RRFK: systems.RRFK, RerankDepth: rerankDepth,
		Assembly: "final rank order; skip chunks that don't fit; continue", ContextFormat: answer.ContextFormat,
	}
	if system != "B3" { // the hash covers only what can change this system's result (ADR-0004 section 4)
		cfg.Reranker, cfg.Fusion, cfg.RRFK, cfg.RerankDepth = "", "", 0, 0
	}
	dir, err := runlog.Dir(runsDir, bench, system, cfg)
	if err != nil {
		return "", nil, err
	}
	st, err := runlog.Open(dir, "retrieve")
	if err != nil {
		return "", nil, err
	}
	defer st.Close()

	var todo []*corpus.Question
	for _, id := range ids {
		q := set.Question(id)
		if q == nil {
			return "", nil, fmt.Errorf("split id %s not in dataset", id)
		}
		if !st.Done(id) && (limit == 0 || len(todo) < limit) {
			todo = append(todo, q)
		}
	}
	fmt.Fprintf(os.Stderr, "%s %s %s chunk=%d: %d done, %d to go -> %s\n", system, bench, splitName, chunk, st.Len(), len(todo), dir)

	qvecs := make([][]float32, len(todo))
	if system != "B1" && len(todo) > 0 {
		texts := make([]string, len(todo))
		for i, q := range todo {
			texts[i] = systems.QueryInstruction + q.Text
		}
		vecs, trunc, err := drv.Embed(texts)
		if err != nil {
			return "", nil, err
		}
		if trunc > 0 {
			return "", nil, fmt.Errorf("%d questions exceed the embedder's input limit", trunc)
		}
		qvecs = vecs
	}
	r := &systems.Retriever{System: system, RerankDepth: rerankDepth, Index: ix, ES: es, Rer: drv}
	for i, q := range todo {
		res, err := r.Retrieve(q.Text, qvecs[i])
		if err != nil {
			return "", nil, fmt.Errorf("%s: %w", q.ID, err)
		}
		ps := make([]answer.Passage, len(res.Ranked))
		for j, id := range res.Ranked {
			if ps[j], err = ix.Passage(id); err != nil {
				return "", nil, err
			}
		}
		rec := RetrieveRecord{QID: q.ID, Result: res, Context: answer.Build(ps, budget), At: time.Now().UTC().Format(time.RFC3339)}
		if err := st.Append(q.ID, rec); err != nil {
			return "", nil, err
		}
		if (i+1)%25 == 0 || i+1 == len(todo) {
			fmt.Fprintf(os.Stderr, "  [%d/%d]\n", i+1, len(todo))
		}
	}
	return dir, ix, nil
}

// ---- scoring retrieval runs (ADR-0007 section 5) ----

// CScore is one answerable question's context metrics.
type CScore struct {
	Key            string  `json:"key"`
	Type           string  `json:"type"`
	AllEvidence    float64 `json:"all_evidence"`
	Recall         float64 `json:"evidence_recall"`
	Hits10         float64 `json:"hits10"`
	MRR10          float64 `json:"mrr10"`
	EvidenceTokens int     `json:"evidence_tokens"`
	Chunks         int     `json:"context_chunks"`
	Docs           int     `json:"context_docs"`
	RerankTrunc    int     `json:"rerank_truncated"`
	Reranked       int     `json:"reranked"`
	Miss           *Misses `json:"missing_facts,omitempty"` // S runs only (ADR-0008 section 3)
}

// Misses locates each gold fact missing from an S context (ADR-0008 section 3), checked in
// this order: Budget, the fact is in some query's reranked list but didn't fit; Retrieval, no
// list has it but a need names the fact's document (its source or title, as whole words);
// Split, no list has it and no need names its document. The original-question query names
// every document, so it never counts as a need here.
type Misses struct {
	Budget    int `json:"budget"`
	Retrieval int `json:"retrieval"`
	Split     int `json:"split"`
}

func locateMisses(q *corpus.Question, set *corpus.Set, ctx, listed []corpus.Span, needs []string, text func(string) string) *Misses {
	var m Misses
	inCtx := metrics.Covered(q.Gold, ctx, text)
	inList := metrics.Covered(q.Gold, listed, text)
	for i, g := range q.Gold {
		if inCtx[i] {
			continue
		}
		if inList[i] {
			m.Budget++
			continue
		}
		d := set.Docs[g.DocID]
		named := false
		for _, n := range needs {
			named = named || systems.Names(n, d.Source) || systems.Names(n, d.Title)
		}
		if named {
			m.Retrieval++
		} else {
			m.Split++
		}
	}
	return &m
}

// chunkSpans rebuilds chunk ids' byte spans with the run's chunk target (deterministic).
type chunkSpans struct {
	set    *corpus.Set
	target int
	cache  map[string][]textproc.Chunk
}

func (c *chunkSpans) span(id string) (corpus.Span, error) {
	i := strings.LastIndex(id, "#")
	if i < 0 {
		return corpus.Span{}, fmt.Errorf("bad chunk id %q", id)
	}
	docID := id[:i]
	ord, err := strconv.Atoi(id[i+1:])
	d := c.set.Docs[docID]
	if err != nil || d == nil {
		return corpus.Span{}, fmt.Errorf("bad chunk id %q", id)
	}
	ch, ok := c.cache[docID]
	if !ok {
		ch = textproc.ChunkDoc(d.ID, d.Text, c.target)
		c.cache[docID] = ch
	}
	if ord >= len(ch) {
		return corpus.Span{}, fmt.Errorf("chunk id %q out of range", id)
	}
	return corpus.Span{DocID: docID, Start: ch[ord].Start, End: ch[ord].End}, nil
}

func (c *chunkSpans) spans(ids []string) ([]corpus.Span, error) {
	out := make([]corpus.Span, len(ids))
	for i, id := range ids {
		s, err := c.span(id)
		if err != nil {
			return nil, err
		}
		out[i] = s
	}
	return out, nil
}

func scoreRetrieveRun(dir, dataDir string) (RetrieveConfig, []CScore, int, error) {
	var cfg RetrieveConfig
	b, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return cfg, nil, 0, err
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return cfg, nil, 0, err
	}
	set, err := loadSet(dataDir, cfg.Bench, cfg.Split)
	if err != nil {
		return cfg, nil, 0, err
	}
	cs := &chunkSpans{set: set, target: cfg.ChunkTarget, cache: map[string][]textproc.Chunk{}}
	text := func(id string) string { return set.Docs[id].Text }
	var out []CScore
	total := 0
	err = runlog.Read(dir, "retrieve", func(line []byte) error {
		var r struct { // the fields B1-B3 and S records share (ADR-0007 section 6)
			QID             string         `json:"qid"`
			Ranked          []string       `json:"ranked"`
			Context         answer.Context `json:"context"`
			RerankTruncated int            `json:"rerank_truncated"`
			Reranked        int            `json:"reranked"`
			Candidates      []struct {
				Rerank *float64 `json:"rerank"`
			} `json:"candidates"`
			Queries []struct { // S records only
				Text   string   `json:"text"`
				Kind   string   `json:"kind"`
				Ranked []string `json:"ranked"`
			} `json:"queries"`
		}
		if err := json.Unmarshal(line, &r); err != nil {
			return err
		}
		total++
		q := set.Question(r.QID)
		if q == nil {
			return fmt.Errorf("%s: unknown qid %s", dir, r.QID)
		}
		if len(q.Gold) == 0 { // null questions have no evidence to cover
			return nil
		}
		ctx, err := cs.spans(r.Context.ChunkIDs)
		if err != nil {
			return err
		}
		ranked, err := cs.spans(r.Ranked)
		if err != nil {
			return err
		}
		m := metrics.ContextMetrics(q.Gold, ctx, ranked, text)
		docs := map[string]bool{}
		for _, s := range ctx {
			docs[s.DocID] = true
		}
		reranked := r.Reranked // S records count it; B3 records mark it per candidate
		for _, c := range r.Candidates {
			if c.Rerank != nil {
				reranked++
			}
		}
		sc := CScore{Key: q.Bench + "/" + q.ID, Type: q.Type, AllEvidence: m.AllEvidence, Recall: m.Recall,
			Hits10: m.Hits10, MRR10: m.MRR10, EvidenceTokens: r.Context.EvidenceTokens, Chunks: len(ctx),
			Docs: len(docs), RerankTrunc: r.RerankTruncated, Reranked: reranked}
		if len(r.Queries) > 0 {
			var listedIDs, needs []string
			for _, qu := range r.Queries {
				listedIDs = append(listedIDs, qu.Ranked...)
				if qu.Kind != "original" {
					needs = append(needs, qu.Text)
				}
			}
			listed, err := cs.spans(listedIDs)
			if err != nil {
				return err
			}
			sc.Miss = locateMisses(q, set, ctx, listed, needs, text)
		}
		out = append(out, sc)
		return nil
	})
	return cfg, out, total, err
}

func printContextHeader() {
	fmt.Printf("  %-44s %4s %8s %7s %7s %7s %7s %6s %5s %8s\n", "", "n", "all-evid", "recall", "hits10", "mrr10", "ev.tok", "chunks", "docs", "rr.trunc")
}

func printContextRow(label string, ss []CScore) {
	if len(ss) == 0 {
		return
	}
	n := float64(len(ss))
	var ae, rc, h, m, tok, ch, dc, tr, rr float64
	for _, s := range ss {
		ae += s.AllEvidence
		rc += s.Recall
		h += s.Hits10
		m += s.MRR10
		tok += float64(s.EvidenceTokens)
		ch += float64(s.Chunks)
		dc += float64(s.Docs)
		tr += float64(s.RerankTrunc)
		rr += float64(s.Reranked)
	}
	trunc := "     -"
	if rr > 0 {
		trunc = fmt.Sprintf("%6.2f%%", 100*tr/rr)
	}
	fmt.Printf("  %-44s %4d %7.1f%% %6.1f%% %6.1f%% %7.3f %7.0f %6.1f %5.1f %8s\n", label, len(ss),
		100*ae/n, 100*rc/n, 100*h/n, m/n, tok/n, ch/n, dc/n, trunc)
}

func writeJSONL(path string, v any) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	switch xs := v.(type) {
	case []CScore:
		for _, x := range xs {
			if err := enc.Encode(x); err != nil {
				return err
			}
		}
	}
	return nil
}

// ctxVersion is the short context-format name for labels, e.g. "ctx-v2"; runs from before the
// format was recorded are "ctx-v1".
func ctxVersion(format string) string {
	if format == "" {
		return "ctx-v1"
	}
	return "ctx-" + strings.TrimPrefix(format[:strings.Index(format+":", ":")], "context-")
}

func scoreRetrieveRuns(dirs []string, dataDir string) error {
	fmt.Println("Context metrics (answerable questions; ADR-0007 section 5)")
	printContextHeader()
	for _, dir := range dirs {
		cfg, ss, total, err := scoreRetrieveRun(dir, dataDir)
		if err != nil {
			return err
		}
		if err := writeJSONL(filepath.Join(dir, "scores.jsonl"), ss); err != nil {
			return err
		}
		label := fmt.Sprintf("%s %s %s chunk=%d", cfg.System, cfg.Bench, ctxVersion(cfg.ContextFormat), cfg.ChunkTarget)
		if strings.HasPrefix(cfg.System, "S") {
			label += fmt.Sprintf(" d=%d", cfg.RerankDepth)
		}
		if cfg.System == "B3" {
			r := cfg.Reranker[strings.LastIndex(cfg.Reranker, "-")+1:]
			label += " rr=" + r[:strings.Index(r+"@", "@")]
			label += fmt.Sprintf(" d=%d", cfg.RerankDepth)
		}
		printContextRow(label, ss)
		byType := map[string][]CScore{}
		var types []string
		for _, s := range ss {
			if _, ok := byType[s.Type]; !ok {
				types = append(types, s.Type)
			}
			byType[s.Type] = append(byType[s.Type], s)
		}
		sort.Strings(types)
		for _, t := range types {
			printContextRow("    "+t, byType[t])
		}
		var ms Misses
		for _, s := range ss {
			if s.Miss != nil {
				ms.Budget, ms.Retrieval, ms.Split = ms.Budget+s.Miss.Budget, ms.Retrieval+s.Miss.Retrieval, ms.Split+s.Miss.Split
			}
		}
		if n := ms.Budget + ms.Retrieval + ms.Split; n > 0 {
			pc := func(x int) float64 { return 100 * float64(x) / float64(n) }
			fmt.Printf("    missing facts %d: budget %d (%.0f%%), retrieval %d (%.0f%%), split %d (%.0f%%)\n",
				n, ms.Budget, pc(ms.Budget), ms.Retrieval, pc(ms.Retrieval), ms.Split, pc(ms.Split))
		}
		if total-len(ss) > 0 {
			fmt.Printf("    (%d of %d questions have no gold evidence and are not scored)\n", total-len(ss), total)
		}
	}
	return nil
}
