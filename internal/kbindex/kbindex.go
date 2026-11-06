// Package kbindex builds and opens the shared chunk index (ADR-0002 section 5, ADR-0006
// section 5, ADR-0007 section 1): chunks with their searchable text, stored chunk vectors,
// and one OpenSearch index per benchmark and chunk target.
package kbindex

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"kb/internal/answer"
	"kb/internal/corpus"
	"kb/internal/models"
	"kb/internal/runlog"
	"kb/internal/search"
	"kb/internal/textproc"
)

// Dim is the embedder's vector size (ADR-0006 section 1).
const Dim = 768

// MaxTruncatedShare is ADR-0006 section 3's limit on chunks over a model's input limit.
const MaxTruncatedShare = 0.02

// Config keys one index build (ADR-0006 section 5).
type Config struct {
	Bench       string            `json:"benchmark"`
	CorpusFile  string            `json:"corpus_file"`
	CorpusSHA   string            `json:"corpus_sha256"`
	ChunkTarget int               `json:"chunk_target_tokens"`
	Tokenizer   string            `json:"tokenizer"`
	Searchable  string            `json:"searchable_text"`
	Embedder    string            `json:"embedder"`
	Versions    map[string]string `json:"versions"`
	Dim         int               `json:"dim"`
}

// Searchable is a chunk's searchable text: header, newline, chunk text (ADR-0002 section 4,
// ADR-0006 amendment). Offsets and citations never include the header.
func Searchable(d *corpus.Document, c textproc.Chunk) string {
	return d.Header() + "\n" + d.Text[c.Start:c.End]
}

type ref struct {
	doc *corpus.Document
	c   textproc.Chunk
}

// Index is an opened index build.
type Index struct {
	Config Config
	Hash   string
	Name   string // OpenSearch index name
	Dir    string
	IDs    []string // chunk ids in build order: documents by id, then ordinal
	chunks map[string]ref
}

// Passage returns the chunk as context input for answer.Build.
func (ix *Index) Passage(id string) (answer.Passage, error) {
	r, ok := ix.chunks[id]
	if !ok {
		return answer.Passage{}, fmt.Errorf("chunk %s not in index %s", id, ix.Name)
	}
	return answer.Passage{Header: r.doc.Header(), DocText: r.doc.Text, Chunk: r.c}, nil
}

// Text returns the chunk's searchable text (what the reranker reads).
func (ix *Index) Text(id string) string {
	r := ix.chunks[id]
	return Searchable(r.doc, r.c)
}

// Span returns the chunk's in-memory byte span.
func (ix *Index) Span(id string) (corpus.Span, bool) {
	r, ok := ix.chunks[id]
	return corpus.Span{DocID: r.c.DocID, Start: r.c.Start, End: r.c.End}, ok
}

func fileSHA(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// Prepare chunks the corpus and opens its index. With build set, missing vectors are computed
// (and stored) and a missing or incomplete OpenSearch index is (re)loaded; otherwise a missing
// piece is an error telling the caller to run `kb ingest`.
func Prepare(set *corpus.Set, bench, corpusFile string, target int, drv *models.Driver,
	es *search.Client, runsDir string, build bool, logf func(string, ...any)) (*Index, error) {
	sha, err := fileSHA(corpusFile)
	if err != nil {
		return nil, err
	}
	cfg := Config{
		Bench: bench, CorpusFile: filepath.Base(corpusFile), CorpusSHA: sha, ChunkTarget: target,
		Tokenizer: textproc.Tokenizer, Searchable: "header\\nchunk_text", Embedder: drv.Info.Models["embedder"],
		Versions: drv.Info.Versions, Dim: Dim,
	}
	ix := &Index{Config: cfg, Hash: runlog.Hash(cfg), chunks: map[string]ref{}}
	ix.Name = strings.ToLower(fmt.Sprintf("kb-%s-%d-%s", bench, target, ix.Hash))
	if ix.Dir, err = runlog.Dir(runsDir, bench, "index", cfg); err != nil {
		return nil, err
	}

	docIDs := make([]string, 0, len(set.Docs))
	for id := range set.Docs {
		docIDs = append(docIDs, id)
	}
	sort.Strings(docIDs)
	for _, id := range docIDs {
		d := set.Docs[id]
		for _, c := range textproc.ChunkDoc(d.ID, d.Text, target) {
			cid := textproc.ChunkID(d.ID, c.Ord)
			ix.IDs = append(ix.IDs, cid)
			ix.chunks[cid] = ref{d, c}
		}
	}

	vecs, err := ix.vectors(drv, build, logf)
	if err != nil {
		return nil, err
	}
	n, err := es.Count(ix.Name)
	if err != nil {
		return nil, err
	}
	if n == len(ix.IDs) {
		return ix, nil
	}
	if !build {
		return nil, fmt.Errorf("OpenSearch index %s has %d of %d chunks; run `kb ingest`", ix.Name, max(n, 0), len(ix.IDs))
	}
	logf("loading %d chunks into OpenSearch index %s", len(ix.IDs), ix.Name)
	if err := es.Delete(ix.Name); err != nil {
		return nil, err
	}
	if err := es.Create(ix.Name, Dim); err != nil {
		return nil, err
	}
	const batch = 500
	for i := 0; i < len(ix.IDs); i += batch {
		var docs []search.Doc
		for j := i; j < min(i+batch, len(ix.IDs)); j++ {
			r := ix.chunks[ix.IDs[j]]
			docs = append(docs, search.Doc{ChunkID: ix.IDs[j], DocID: r.doc.ID, Ord: r.c.Ord, Text: Searchable(r.doc, r.c), Vector: vecs[j]})
		}
		if err := es.Bulk(ix.Name, docs); err != nil {
			return nil, err
		}
	}
	if err := es.Refresh(ix.Name); err != nil {
		return nil, err
	}
	if n, err = es.Count(ix.Name); err != nil || n != len(ix.IDs) {
		return nil, fmt.Errorf("index %s holds %d of %d chunks after loading (%v)", ix.Name, n, len(ix.IDs), err)
	}
	return ix, nil
}

// Build report, written once per vector computation.
type report struct {
	Chunks    int     `json:"chunks"`
	Truncated int     `json:"truncated"`
	Share     float64 `json:"truncated_share"`
	Device    string  `json:"device"`
}

// vectors loads the stored chunk vectors, computing and storing them first if allowed.
func (ix *Index) vectors(drv *models.Driver, build bool, logf func(string, ...any)) ([][]float32, error) {
	vp := filepath.Join(ix.Dir, "vectors.f32")
	idp := filepath.Join(ix.Dir, "chunks.txt")
	if vecs, err := readVectors(vp, idp, ix.IDs); err == nil {
		return vecs, nil
	} else if !build {
		return nil, fmt.Errorf("%v; run `kb ingest`", err)
	}
	texts := make([]string, len(ix.IDs))
	for i, id := range ix.IDs {
		texts[i] = ix.Text(id)
	}
	logf("embedding %d chunks for %s on %s", len(texts), ix.Name, drv.Info.Device)
	vecs, trunc, err := drv.Embed(texts)
	if err != nil {
		return nil, err
	}
	share := float64(trunc) / float64(len(texts))
	if share > MaxTruncatedShare {
		return nil, fmt.Errorf("%d of %d chunks (%.2f%%) exceed the embedder's input limit; ADR-0006 allows at most 2%%", trunc, len(texts), 100*share)
	}
	for i, v := range vecs {
		if len(v) != Dim {
			return nil, fmt.Errorf("chunk %s: vector has %d dimensions, want %d", ix.IDs[i], len(v), Dim)
		}
	}
	if err := writeVectors(vp, idp, ix.IDs, vecs); err != nil {
		return nil, err
	}
	b, _ := json.MarshalIndent(report{len(texts), trunc, share, drv.Info.Device}, "", "  ")
	return vecs, os.WriteFile(filepath.Join(ix.Dir, "build.json"), append(b, '\n'), 0o644)
}

// Vectors are stored as little-endian float32 rows in the order of chunks.txt.
func writeVectors(vp, idp string, ids []string, vecs [][]float32) error {
	if err := os.WriteFile(idp+".part", []byte(strings.Join(ids, "\n")+"\n"), 0o644); err != nil {
		return err
	}
	f, err := os.Create(vp + ".part")
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	buf := make([]byte, 4)
	for _, v := range vecs {
		for _, x := range v {
			binary.LittleEndian.PutUint32(buf, math.Float32bits(x))
			w.Write(buf)
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(idp+".part", idp); err != nil {
		return err
	}
	return os.Rename(vp+".part", vp)
}

func readVectors(vp, idp string, ids []string) ([][]float32, error) {
	b, err := os.ReadFile(idp)
	if err != nil {
		return nil, fmt.Errorf("no stored vectors")
	}
	if string(b) != strings.Join(ids, "\n")+"\n" {
		return nil, fmt.Errorf("stored vectors are for a different chunk list")
	}
	raw, err := os.ReadFile(vp)
	if err != nil || len(raw) != len(ids)*Dim*4 {
		return nil, fmt.Errorf("stored vectors are missing or incomplete")
	}
	vecs := make([][]float32, len(ids))
	for i := range vecs {
		v := make([]float32, Dim)
		for j := range v {
			v[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[(i*Dim+j)*4:]))
		}
		vecs[i] = v
	}
	return vecs, nil
}
