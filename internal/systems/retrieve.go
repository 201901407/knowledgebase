package systems

import (
	"fmt"
	"sort"

	"kb/internal/kbindex"
	"kb/internal/models"
	"kb/internal/search"
)

// Retrieval parameters (ADR-0007 sections 2 and 3). They go into every run config.
const (
	FirstStageDepth = 50 // BM25 top-k and dense top-k
	RRFK            = 60 // reciprocal rank fusion constant
	RerankDepth     = 50 // default number of fused candidates passed to the reranker
)

// QueryInstruction is the embedder's retrieval instruction for queries (ADR-0006 section 1).
// Chunks are embedded without it.
const QueryInstruction = "Represent this sentence for searching relevant passages: "

// Candidate is one chunk a system considered, with every score it computed (ADR-0007 section 6).
// Ranks start at 1; 0 means the chunk wasn't in that list.
type Candidate struct {
	Chunk     string   `json:"chunk"`
	BM25Rank  int      `json:"bm25_rank,omitempty"`
	BM25      float64  `json:"bm25,omitempty"`
	DenseRank int      `json:"dense_rank,omitempty"`
	Dense     float64  `json:"dense,omitempty"`
	RRF       float64  `json:"rrf,omitempty"`
	Rerank    *float64 `json:"rerank,omitempty"`
}

// Result is a system's retrieval for one question: candidates and the final ranked list.
type Result struct {
	Candidates      []Candidate `json:"candidates"`
	Ranked          []string    `json:"ranked"`
	RerankTruncated int         `json:"rerank_truncated"`
}

// Retriever runs B1, B2 or B3 against one index.
type Retriever struct {
	System      string // "B1", "B2" or "B3"
	RerankDepth int    // B3: fused candidates reranked (ADR-0007 section 3)
	Index       *kbindex.Index
	ES          *search.Client
	Rer         models.Reranker
}

// Retrieve runs the system for one question. qvec is the question's embedding (with the query
// instruction); B1 ignores it.
func (r *Retriever) Retrieve(question string, qvec []float32) (Result, error) {
	return r.RetrieveAgainst(question, question, qvec)
}

// RetrieveAgainst searches with query but has B3's reranker score candidates against rerankText
// (the whole question, for the S - per-need scoring ablation, ADR-0008 section 7).
func (r *Retriever) RetrieveAgainst(question, rerankText string, qvec []float32) (Result, error) {
	var bm, dn []search.Hit
	var err error
	if r.System == "B1" || r.System == "B3" {
		if bm, err = r.ES.BM25(r.Index.Name, question, FirstStageDepth); err != nil {
			return Result{}, err
		}
	}
	if r.System == "B2" || r.System == "B3" {
		if dn, err = r.ES.Dense(r.Index.Name, qvec, FirstStageDepth); err != nil {
			return Result{}, err
		}
	}
	switch r.System {
	case "B1":
		return fromList(bm, true), nil
	case "B2":
		return fromList(dn, false), nil
	case "B3":
		return r.hybrid(rerankText, bm, dn)
	}
	return Result{}, fmt.Errorf("unknown retrieval system %q", r.System)
}

func fromList(hits []search.Hit, bm25 bool) Result {
	var res Result
	for i, h := range hits {
		c := Candidate{Chunk: h.ChunkID}
		if bm25 {
			c.BM25Rank, c.BM25 = i+1, h.Score
		} else {
			c.DenseRank, c.Dense = i+1, h.Score
		}
		res.Candidates = append(res.Candidates, c)
		res.Ranked = append(res.Ranked, h.ChunkID)
	}
	return res
}

// Fuse merges ranked lists by reciprocal rank fusion: score = Σ 1/(k + rank), ranks from 1.
// The result is sorted by fused score, ties by chunk id (ADR-0007 section 3).
func Fuse(bm, dn []search.Hit, k int) []Candidate {
	idx := map[string]int{}
	var cs []Candidate
	get := func(id string) *Candidate {
		if i, ok := idx[id]; ok {
			return &cs[i]
		}
		idx[id] = len(cs)
		cs = append(cs, Candidate{Chunk: id})
		return &cs[len(cs)-1]
	}
	for i, h := range bm {
		c := get(h.ChunkID)
		c.BM25Rank, c.BM25 = i+1, h.Score
		c.RRF += 1 / float64(k+i+1)
	}
	for i, h := range dn {
		c := get(h.ChunkID)
		c.DenseRank, c.Dense = i+1, h.Score
		c.RRF += 1 / float64(k+i+1)
	}
	sort.SliceStable(cs, func(i, j int) bool {
		if cs[i].RRF != cs[j].RRF {
			return cs[i].RRF > cs[j].RRF
		}
		return cs[i].Chunk < cs[j].Chunk
	})
	return cs
}

func (r *Retriever) hybrid(rerankText string, bm, dn []search.Hit) (Result, error) {
	fused := Fuse(bm, dn, RRFK)
	top := fused[:min(r.RerankDepth, len(fused))]
	texts := make([]string, len(top))
	for i, c := range top {
		texts[i] = r.Index.Text(c.Chunk)
	}
	scores, trunc, err := r.Rer.Rerank(rerankText, texts)
	if err != nil {
		return Result{}, err
	}
	for i := range top {
		s := scores[i]
		top[i].Rerank = &s
	}
	ranked := append([]Candidate(nil), top...)
	sort.SliceStable(ranked, func(i, j int) bool {
		if *ranked[i].Rerank != *ranked[j].Rerank {
			return *ranked[i].Rerank > *ranked[j].Rerank
		}
		return ranked[i].Chunk < ranked[j].Chunk
	})
	res := Result{Candidates: fused, RerankTruncated: trunc}
	for _, c := range ranked {
		res.Ranked = append(res.Ranked, c.Chunk)
	}
	return res, nil
}
