// Package systems assembles evidence for each compared system (ADR-0003 section 2).
package systems

import (
	"sort"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/textproc"
)

// Chunker chunks documents on demand and caches the result (ADR-0002 section 2).
type Chunker struct {
	Target int
	cache  map[string][]textproc.Chunk
}

func NewChunker(target int) *Chunker {
	return &Chunker{Target: target, cache: map[string][]textproc.Chunk{}}
}

func (c *Chunker) Doc(d *corpus.Document) []textproc.Chunk {
	if ch, ok := c.cache[d.ID]; ok {
		return ch
	}
	ch := textproc.ChunkDoc(d.ID, d.Text, c.Target)
	c.cache[d.ID] = ch
	return ch
}

// GoldPassages is the C1 (oracle) context: every chunk that overlaps a gold span, ordered by
// document id and then position, so the order doesn't reveal the hop order (ADR-0005 section 2.2).
func GoldPassages(set *corpus.Set, q *corpus.Question, ch *Chunker) []answer.Passage {
	type key struct {
		doc string
		ord int
	}
	seen := map[key]bool{}
	var ps []answer.Passage
	for _, g := range q.Gold {
		d := set.Docs[g.DocID]
		for _, c := range ch.Doc(d) {
			if c.Start < g.End && g.Start < c.End && !seen[key{d.ID, c.Ord}] {
				seen[key{d.ID, c.Ord}] = true
				ps = append(ps, answer.Passage{Header: d.Header(), DocText: d.Text, Chunk: c})
			}
		}
	}
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].Chunk.DocID != ps[j].Chunk.DocID {
			return ps[i].Chunk.DocID < ps[j].Chunk.DocID
		}
		return ps[i].Chunk.Ord < ps[j].Chunk.Ord
	})
	return ps
}
