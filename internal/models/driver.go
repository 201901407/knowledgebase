// Package models runs the embedding model and reranker through the Python driver
// (ADR-0006 section 8) behind the Embedder and Reranker interfaces (ADR-0004 section 6).
package models

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
)

// Embedder returns one L2-normalised vector per text and how many texts were truncated.
type Embedder interface {
	Embed(texts []string) ([][]float32, int, error)
}

// Reranker returns one relevance score per (query, text) pair and how many were truncated.
type Reranker interface {
	Rerank(query string, texts []string) ([]float64, int, error)
}

// Info is what the driver reports at start-up; it goes into every config hash.
type Info struct {
	Models   map[string]string `json:"models"`
	Versions map[string]string `json:"versions"`
	Device   string            `json:"device"`
}

// Driver is the child process. It is not safe for concurrent use.
type Driver struct {
	cmd  *exec.Cmd
	in   io.WriteCloser
	out  *bufio.Reader
	Info Info
}

// embedBatch is how many texts go in one request; the driver sorts within a request.
const embedBatch = 2048

// Stderr receives the driver process's own diagnostics (library warnings, load progress).
var Stderr io.Writer = os.Stderr

// Start launches `python -I script modelsDir reranker` and waits for its ready line. reranker is
// the reranker's directory name under modelsDir; the driver reports its pinned revision.
func Start(python, script, modelsDir, reranker string) (*Driver, error) {
	cmd := exec.Command(python, "-I", script, modelsDir, reranker)
	cmd.Stderr = Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start model driver: %w", err)
	}
	d := &Driver{cmd: cmd, in: in, out: bufio.NewReader(out)}
	var ready struct {
		Ready bool `json:"ready"`
		Info
	}
	if err := d.read(&ready); err != nil {
		d.Close()
		return nil, err
	}
	if !ready.Ready || ready.Models["embedder"] == "" || ready.Models["reranker"] == "" {
		d.Close()
		return nil, errors.New("model driver did not report ready with both models")
	}
	d.Info = ready.Info
	return d, nil
}

func (d *Driver) read(v any) error {
	line, err := d.out.ReadBytes('\n')
	if err != nil {
		return fmt.Errorf("model driver exited: %w", err)
	}
	var e struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(line, &e) == nil && e.Error != "" {
		return fmt.Errorf("model driver: %s", e.Error)
	}
	return json.Unmarshal(line, v)
}

func (d *Driver) call(req, resp any) error {
	b, err := json.Marshal(req)
	if err != nil {
		return err
	}
	if _, err := d.in.Write(append(b, '\n')); err != nil {
		return fmt.Errorf("model driver: %w", err)
	}
	return d.read(resp)
}

func (d *Driver) Embed(texts []string) ([][]float32, int, error) {
	out := make([][]float32, 0, len(texts))
	trunc := 0
	for i := 0; i < len(texts); i += embedBatch {
		j := min(i+embedBatch, len(texts))
		var r struct {
			Vectors   [][]float32 `json:"vectors"`
			Truncated int         `json:"truncated"`
		}
		if err := d.call(map[string]any{"op": "embed", "texts": texts[i:j]}, &r); err != nil {
			return nil, 0, err
		}
		if len(r.Vectors) != j-i {
			return nil, 0, fmt.Errorf("model driver returned %d vectors for %d texts", len(r.Vectors), j-i)
		}
		out = append(out, r.Vectors...)
		trunc += r.Truncated
	}
	return out, trunc, nil
}

func (d *Driver) Rerank(query string, texts []string) ([]float64, int, error) {
	var r struct {
		Scores    []float64 `json:"scores"`
		Truncated int       `json:"truncated"`
	}
	if err := d.call(map[string]any{"op": "rerank", "query": query, "texts": texts}, &r); err != nil {
		return nil, 0, err
	}
	if len(r.Scores) != len(texts) {
		return nil, 0, fmt.Errorf("model driver returned %d scores for %d texts", len(r.Scores), len(texts))
	}
	return r.Scores, r.Truncated, nil
}

// Close ends the driver: closing stdin makes it exit cleanly.
func (d *Driver) Close() error {
	d.in.Close()
	return d.cmd.Wait()
}
