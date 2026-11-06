// Package search is a minimal OpenSearch client for the shared chunk index (ADR-0007).
package search

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

type Client struct {
	URL  string
	HTTP *http.Client
}

func New(url string) *Client {
	return &Client{URL: url, HTTP: &http.Client{Timeout: 120 * time.Second}}
}

// Doc is one indexed chunk. Text is the searchable text (header + "\n" + chunk text).
type Doc struct {
	ChunkID string    `json:"chunk_id"`
	DocID   string    `json:"doc_id"`
	Ord     int       `json:"ord"`
	Text    string    `json:"text"`
	Vector  []float32 `json:"vector"`
}

// Hit is one result, in engine order: score descending, then chunk id ascending.
type Hit struct {
	ChunkID string  `json:"chunk_id"`
	Score   float64 `json:"score"`
}

func (c *Client) do(method, path string, body []byte, ctype string, out any) error {
	req, err := http.NewRequest(method, c.URL+path, bytes.NewReader(body))
	if err != nil {
		return err
	}
	if body != nil {
		req.Header.Set("Content-Type", ctype)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return fmt.Errorf("opensearch %s %s: %w", method, path, err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return fmt.Errorf("opensearch %s %s: %s: %.500s", method, path, resp.Status, b)
	}
	if out != nil {
		return json.Unmarshal(b, out)
	}
	return nil
}

func (c *Client) json(method, path string, body, out any) error {
	var b []byte
	if body != nil {
		var err error
		if b, err = json.Marshal(body); err != nil {
			return err
		}
	}
	return c.do(method, path, b, "application/json", out)
}

// Count returns the number of documents in an index, or -1 if it doesn't exist.
func (c *Client) Count(index string) (int, error) {
	req, _ := http.NewRequest(http.MethodHead, c.URL+"/"+index, nil)
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, fmt.Errorf("opensearch: %w", err)
	}
	resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return -1, nil
	}
	var r struct {
		Count int `json:"count"`
	}
	if err := c.json(http.MethodGet, "/"+index+"/_count", nil, &r); err != nil {
		return 0, err
	}
	return r.Count, nil
}

func (c *Client) Delete(index string) error {
	return c.json(http.MethodDelete, "/"+index+"?ignore_unavailable=true", nil, nil)
}

// Create makes an index with ADR-0007 section 1's settings: one shard, no replicas, no
// approximate k-NN graph (dense search is exact), BM25 defaults with the english analyser.
func (c *Client) Create(index string, dim int) error {
	return c.json(http.MethodPut, "/"+index, map[string]any{
		"settings": map[string]any{"number_of_shards": 1, "number_of_replicas": 0, "index.knn": false},
		"mappings": map[string]any{"dynamic": "strict", "properties": map[string]any{
			"chunk_id": map[string]any{"type": "keyword"},
			"doc_id":   map[string]any{"type": "keyword"},
			"ord":      map[string]any{"type": "integer"},
			"text":     map[string]any{"type": "text", "analyzer": "english"},
			"vector":   map[string]any{"type": "knn_vector", "dimension": dim},
		}},
	}, nil)
}

// Bulk indexes docs (document id = chunk id) and fails if any item failed.
func (c *Client) Bulk(index string, docs []Doc) error {
	var b bytes.Buffer
	enc := json.NewEncoder(&b)
	for _, d := range docs {
		enc.Encode(map[string]any{"index": map[string]any{"_index": index, "_id": d.ChunkID}})
		enc.Encode(d)
	}
	var r struct {
		Errors bool              `json:"errors"`
		Items  []json.RawMessage `json:"items"`
	}
	if err := c.do(http.MethodPost, "/_bulk", b.Bytes(), "application/x-ndjson", &r); err != nil {
		return err
	}
	if r.Errors || len(r.Items) != len(docs) {
		return fmt.Errorf("opensearch bulk: %d items, errors=%v; first: %.300s", len(r.Items), r.Errors, first(r.Items))
	}
	return nil
}

func first(items []json.RawMessage) string {
	if len(items) == 0 {
		return ""
	}
	return string(items[0])
}

func (c *Client) Refresh(index string) error {
	return c.json(http.MethodPost, "/"+index+"/_refresh", nil, nil)
}

// sorted is every query's ordering: score descending, ties by chunk id (ADR-0007).
var sorted = []any{map[string]any{"_score": "desc"}, map[string]any{"chunk_id": "asc"}}

func (c *Client) search(index string, query map[string]any, k int) ([]Hit, error) {
	var r struct {
		Hits struct {
			Hits []struct {
				Score  float64 `json:"_score"`
				Source struct {
					ChunkID string `json:"chunk_id"`
				} `json:"_source"`
			} `json:"hits"`
		} `json:"hits"`
	}
	body := map[string]any{"size": k, "track_scores": true, "_source": []string{"chunk_id"}, "sort": sorted, "query": query}
	if err := c.json(http.MethodPost, "/"+index+"/_search", body, &r); err != nil {
		return nil, err
	}
	hits := make([]Hit, len(r.Hits.Hits))
	for i, h := range r.Hits.Hits {
		hits[i] = Hit{ChunkID: h.Source.ChunkID, Score: h.Score}
	}
	return hits, nil
}

// BM25 is B1's query: a match query on the searchable text (ADR-0007 section 2).
func (c *Client) BM25(index, query string, k int) ([]Hit, error) {
	return c.search(index, map[string]any{"match": map[string]any{"text": query}}, k)
}

// Dense is B2's query: exact cosine scoring against every chunk vector (ADR-0007 section 2).
// The engine's cosinesimil score is monotonic in cosine similarity.
func (c *Client) Dense(index string, vec []float32, k int) ([]Hit, error) {
	return c.search(index, map[string]any{"script_score": map[string]any{
		"query": map[string]any{"match_all": map[string]any{}},
		"script": map[string]any{"source": "knn_score", "lang": "knn", "params": map[string]any{
			"field": "vector", "query_value": vec, "space_type": "cosinesimil",
		}},
	}}, k)
}
