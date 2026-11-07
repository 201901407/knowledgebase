// Package llm is a minimal OpenAI-compatible chat client (ADR-0004 section 6).
package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// ErrQuotaExhausted means the provider asked us to wait longer than MaxWait (e.g. a daily
// token cap). Finished questions are already recorded, so a later rerun resumes.
var ErrQuotaExhausted = errors.New("provider quota exhausted; rerun later to resume")

// maxRateLimited caps consecutive short rate-limit waits for one request.
const maxRateLimited = 30

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type Request struct {
	Model               string    `json:"model"`
	Messages            []Message `json:"messages"`
	Temperature         float64   `json:"temperature"`
	Seed                int       `json:"seed,omitempty"` // 0: not sent
	MaxCompletionTokens int       `json:"max_completion_tokens"`
	ReasoningEffort     string    `json:"reasoning_effort,omitempty"`
	ReasoningFormat     string    `json:"reasoning_format,omitempty"` // e.g. "hidden": reasoning kept out of the reply
	TopP                float64   `json:"top_p,omitempty"`            // 0: not sent
	ResponseFormat      any       `json:"response_format,omitempty"`  // e.g. a JSON schema the reply must match
}

type Response struct {
	Content          string `json:"-"`
	FinishReason     string `json:"finish_reason"`
	PromptTokens     int    `json:"prompt_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	ReasoningTokens  int    `json:"reasoning_tokens"`
	LatencyMs        int64  `json:"latency_ms"` // the successful attempt only, excluding rate-limit waits
}

// LLM is the model interface every system depends on (ADR-0004 section 6).
type LLM interface {
	Chat(ctx context.Context, req Request) (Response, error)
}

// Client implements LLM for any OpenAI-compatible chat endpoint.
type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
	MaxWait time.Duration // longest rate-limit wait we sit through
	Log     func(format string, args ...any)
}

func New(baseURL, apiKey string) *Client {
	return &Client{
		BaseURL: strings.TrimRight(baseURL, "/"), APIKey: apiKey,
		HTTP: &http.Client{Timeout: 180 * time.Second}, MaxWait: 10 * time.Minute,
		Log: func(string, ...any) {},
	}
}

type apiResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage struct {
		PromptTokens            int `json:"prompt_tokens"`
		CompletionTokens        int `json:"completion_tokens"`
		CompletionTokensDetails struct {
			ReasoningTokens int `json:"reasoning_tokens"`
		} `json:"completion_tokens_details"`
	} `json:"usage"`
}

// Chat sends one request. Rate limits (429) are waited out up to MaxWait; server errors and
// network failures are retried with exponential backoff; other errors are returned as is.
func (c *Client) Chat(ctx context.Context, req Request) (Response, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return Response{}, err
	}
	backoff := 2 * time.Second
	limited := 0
	for attempt := 1; ; attempt++ {
		hr, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/chat/completions", bytes.NewReader(body))
		if err != nil {
			return Response{}, err
		}
		hr.Header.Set("Content-Type", "application/json")
		hr.Header.Set("Authorization", "Bearer "+c.APIKey)
		t0 := time.Now()
		resp, err := c.HTTP.Do(hr)
		if err != nil {
			if attempt >= 6 {
				return Response{}, err
			}
			c.Log("network error (attempt %d): %v; retrying in %s", attempt, err, backoff)
			sleep(ctx, backoff)
			backoff *= 2
			continue
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		latency := time.Since(t0).Milliseconds()

		switch {
		case resp.StatusCode == http.StatusTooManyRequests:
			limited++
			attempt-- // rate limits have their own budget; they don't use up error retries
			wait := retryAfter(resp.Header)
			if wait > c.MaxWait {
				return Response{}, fmt.Errorf("%w (asked to wait %s): %s", ErrQuotaExhausted, wait.Round(time.Second), snippet(raw))
			}
			if limited > maxRateLimited {
				return Response{}, fmt.Errorf("%w (%d rate-limit retries in a row): %s", ErrQuotaExhausted, maxRateLimited, snippet(raw))
			}
			c.Log("rate limited; waiting %s", wait.Round(100*time.Millisecond))
			sleep(ctx, wait+250*time.Millisecond)
			continue
		case resp.StatusCode >= 500 || providerParseFailure(resp.StatusCode, raw):
			if attempt >= 6 {
				return Response{}, fmt.Errorf("server error %d: %s", resp.StatusCode, snippet(raw))
			}
			c.Log("server error %d (attempt %d); retrying in %s: %s", resp.StatusCode, attempt, backoff, snippet(raw))
			sleep(ctx, backoff)
			backoff *= 2
			continue
		case resp.StatusCode != http.StatusOK:
			return Response{}, fmt.Errorf("request failed %d: %s", resp.StatusCode, snippet(raw))
		}

		var ar apiResponse
		if err := json.Unmarshal(raw, &ar); err != nil || len(ar.Choices) == 0 {
			return Response{}, fmt.Errorf("unexpected response: %s", snippet(raw))
		}
		return Response{
			Content: ar.Choices[0].Message.Content, FinishReason: ar.Choices[0].FinishReason,
			PromptTokens: ar.Usage.PromptTokens, CompletionTokens: ar.Usage.CompletionTokens,
			ReasoningTokens: ar.Usage.CompletionTokensDetails.ReasoningTokens, LatencyMs: latency,
		}, nil
	}
}

// retryAfter reads Retry-After (seconds), falling back to Groq-style reset headers ("7.66s").
func retryAfter(h http.Header) time.Duration {
	if v := h.Get("Retry-After"); v != "" {
		if s, err := strconv.ParseFloat(v, 64); err == nil {
			return time.Duration(s * float64(time.Second))
		}
	}
	var best time.Duration
	for _, k := range []string{"X-Ratelimit-Reset-Tokens", "X-Ratelimit-Reset-Requests"} {
		if d, err := time.ParseDuration(h.Get(k)); err == nil && d > best {
			best = d
		}
	}
	if best == 0 {
		best = 10 * time.Second
	}
	return best
}

func sleep(ctx context.Context, d time.Duration) {
	select {
	case <-ctx.Done():
	case <-time.After(d):
	}
}

func snippet(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > 400 {
		s = s[:400] + "…"
	}
	return s
}

// providerParseFailure reports the provider rejecting its own model's output (Groq: 400, code
// output_parse_failed, or json_validate_failed when the reply breaks the requested JSON schema).
// It is transient, so it is retried like a server error (ADR-0004 section 4).
func providerParseFailure(status int, body []byte) bool {
	b := string(body)
	return status == http.StatusBadRequest &&
		(strings.Contains(b, `"output_parse_failed"`) || strings.Contains(b, `"json_validate_failed"`))
}
