# Architecture Decision Records

Each architectural decision is recorded here. Code and docs that depend on a decision should reference its ADR number.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-benchmark-selection.md) | Benchmark selection | Accepted (amended by 0003) |
| [0002](0002-document-chunk-model.md) | Document, chunk and citation model | Accepted (open questions resolved by 0005; amended by 0006) |
| [0003](0003-evaluation-protocol.md) | Evaluation protocol | Accepted (amended by 0004, 0005, 0006, 0008) |
| [0004](0004-tech-stack.md) | Tech stack and run model | Accepted (amended by 0005, 0006; open questions resolved by 0006, 0007) |
| [0005](0005-models-and-budget.md) | Models, tokenizer and evidence budget | Accepted (amended by 0006) |
| [0006](0006-retrieval-models-and-runtime.md) | Retrieval models, model runtime and tuning scope | Accepted (reranker amended by 0007) |
| [0007](0007-baselines-and-context-assembly.md) | Baselines B1–B3, retrieval and context assembly | Accepted (reranker and chunk size revised in its section 7) |
| [0008](0008-context-layer-method.md) | The context layer (system S) | Accepted |

## Template

```markdown
# ADR-NNNN: <title>

- **Status:** Proposed | Accepted | Superseded by ADR-XXXX

## Decision
## Context (and decision drivers)
## Options considered
## Evidence
## Consequences
## Open questions
```
