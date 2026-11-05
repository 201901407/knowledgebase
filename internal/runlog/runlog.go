// Package runlog stores resumable stage outputs (ADR-0004 section 4):
//
//	runs/<benchmark>/<system>-<config_hash>/<stage>.jsonl
//
// Each finished question appends one JSON line. On rerun, finished questions are skipped,
// and a half-written last line left by a crash is dropped.
package runlog

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// Hash is the first 12 hex chars of SHA-256 over the JSON encoding of v (struct fields in
// declaration order, map keys sorted), so any config change gives a new run directory.
func Hash(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])[:12]
}

// Dir returns the run directory for a config, writing config.json the first time.
func Dir(root, bench, system string, cfg any) (string, error) {
	dir := filepath.Join(root, bench, system+"-"+Hash(cfg))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	p := filepath.Join(dir, "config.json")
	if _, err := os.Stat(p); os.IsNotExist(err) {
		b, _ := json.MarshalIndent(cfg, "", "  ")
		if err := os.WriteFile(p, append(b, '\n'), 0o644); err != nil {
			return "", err
		}
	}
	return dir, nil
}

// Stage is one append-only JSONL stage file.
type Stage struct {
	f    *os.File
	done map[string]bool
}

type idOnly struct {
	QID string `json:"qid"`
}

// Open opens (or creates) a stage file and records which questions are already finished.
func Open(dir, stage string) (*Stage, error) {
	p := filepath.Join(dir, stage+".jsonl")
	b, err := os.ReadFile(p)
	if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	if i := bytes.LastIndexByte(b, '\n'); len(b) > 0 && i != len(b)-1 {
		b = b[:i+1] // drop a half-written last line
		if err := os.WriteFile(p, b, 0o644); err != nil {
			return nil, err
		}
	}
	s := &Stage{done: map[string]bool{}}
	sc := bufio.NewScanner(bytes.NewReader(b))
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		var r idOnly
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return nil, fmt.Errorf("%s: %w", p, err)
		}
		s.done[r.QID] = true
	}
	if s.f, err = os.OpenFile(p, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Stage) Done(qid string) bool { return s.done[qid] }
func (s *Stage) Len() int             { return len(s.done) }
func (s *Stage) Close() error         { return s.f.Close() }

// Append writes one record. The record must have a "qid" field.
func (s *Stage) Append(qid string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := s.f.Write(append(b, '\n')); err != nil {
		return err
	}
	s.done[qid] = true
	return nil
}

// Read decodes every line of a stage file into fn.
func Read(dir, stage string, fn func(line []byte) error) error {
	b, err := os.ReadFile(filepath.Join(dir, stage+".jsonl"))
	if err != nil {
		return err
	}
	sc := bufio.NewScanner(bytes.NewReader(b))
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	for sc.Scan() {
		if err := fn(sc.Bytes()); err != nil {
			return err
		}
	}
	return sc.Err()
}
