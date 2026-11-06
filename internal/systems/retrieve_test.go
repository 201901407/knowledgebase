package systems

import (
	"math"
	"testing"

	"kb/internal/search"
)

func TestFuseRRF(t *testing.T) {
	bm := []search.Hit{{ChunkID: "a#0", Score: 9}, {ChunkID: "b#0", Score: 5}}
	dn := []search.Hit{{ChunkID: "b#0", Score: 0.9}, {ChunkID: "c#0", Score: 0.8}}
	got := Fuse(bm, dn, 60)
	// b: 1/62 + 1/61 ; a: 1/61 ; c: 1/62
	want := []struct {
		id  string
		rrf float64
	}{{"b#0", 1.0/62 + 1.0/61}, {"a#0", 1.0 / 61}, {"c#0", 1.0 / 62}}
	if len(got) != len(want) {
		t.Fatalf("got %d candidates, want %d", len(got), len(want))
	}
	for i, w := range want {
		if got[i].Chunk != w.id || math.Abs(got[i].RRF-w.rrf) > 1e-12 {
			t.Errorf("rank %d: got %s %.6f, want %s %.6f", i+1, got[i].Chunk, got[i].RRF, w.id, w.rrf)
		}
	}
	if got[0].BM25Rank != 2 || got[0].DenseRank != 1 {
		t.Errorf("b#0 should keep both ranks, got bm25 %d dense %d", got[0].BM25Rank, got[0].DenseRank)
	}
}

func TestFuseTiesByChunkID(t *testing.T) {
	// z only in BM25 at rank 1, a only in dense at rank 1: equal fused scores.
	got := Fuse([]search.Hit{{ChunkID: "z#0"}}, []search.Hit{{ChunkID: "a#0"}}, 60)
	if got[0].Chunk != "a#0" || got[1].Chunk != "z#0" {
		t.Errorf("tie should go to the smaller chunk id, got %s then %s", got[0].Chunk, got[1].Chunk)
	}
}
