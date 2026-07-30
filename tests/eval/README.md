# Evaluation System

This directory contains the regression evaluation suite for the nutrition assistant.

## Run

```bash
python -m tests.eval.run_eval
```

By default the runner forces mock LLM mode, initializes the local SQLite database,
runs every case in `eval_cases.yaml`, and writes reports to `output/eval`.

Useful options:

```bash
python -m tests.eval.run_eval --ids 1,3,8
python -m tests.eval.run_eval --backend sync
python -m tests.eval.run_eval --fail-under 100
python -m tests.eval.run_eval --live
```

Use `--live` only when you intentionally want to evaluate the configured external
LLM instead of the deterministic mock model.

## Case Schema

Each YAML case can define:

- `query`: user input.
- `context`: optional conversation history, profile, restrictions, or meal metadata.
- `expected.intent`: expected router intent.
- `expected.contains_all`: all keywords that must appear in the flattened response.
- `expected.contains_any`: groups where at least one keyword per group must appear.
- `expected.numeric`: numeric checks near a keyword, with tolerance.
- `expected.forbidden`: strings that must not appear.
- `expected.result`: structural checks on the raw orchestrator result.
  - `tool_route`: require a specific backend tool route, such as `text2sql`
    or `rag`.
- `expected.evidence_keywords`: evidence groups for RAG retrieval evaluation.
  A retrieved document is relevant to a group only when it contains every keyword
  in that group.
- `expected.relevant_doc_ids`: optional stable document ids for retrieval
  evaluation when the corpus provides them.
- `expected.retrieval`: optional retrieval gates such as `min_recall_at_5`,
  `min_recall_at_10`, `min_mrr`, and `min_ndcg_at_10`.
- `expected.max_latency_ms`: latency budget for the case.

The runner reports metrics by dimension: `intent`, `content`, `safety`, `tool`,
and `latency`. It also reports tool-specific metrics for Text2SQL and RAG,
including tagged-case pass rate, route hit rate, average latency, Text2SQL row
counts, and RAG recall counts/top scores. For cases with retrieval evidence
labels, the report also includes `Recall@5`, `Recall@10`, `MRR`, `nDCG@5`,
and `nDCG@10`.

## Reports

Every run writes:

- `output/eval/eval_report_<timestamp>.json`
- `output/eval/eval_report_<timestamp>.md`
- `output/eval/latest.json`
- `output/eval/latest.md`

The JSON artifact keeps per-case raw results and scoring details. The Markdown
artifact is meant for quick review.
