# ADR 0002: OpenAI models for the agent, Gemini as judge, 2 runs per item

Status: accepted. Supporting files: `results/2026-12-06_baseline.json`,
`results/2026-12-06_graph.json` (key `models`), `results/2026-12-07_graph-fast2.json`.

## Context

The plan used free-tier providers only (Mistral, Groq, Gemini). During the 2026-12-05 runs the
free tiers blocked the work: a Mistral model was not allowed on the free plan (0 requests per
minute), Groq's daily token quota ran out mid-run, and evaluation runs of 100 items × 5 runs could
not finish within one day's quotas.

## Decision

- Answer models (router, synthesizer, SQL): `openai/gpt-6-luna`, paid, cheap per question (the
  cost per question is in each result file, `cost_per_item_usd`).
- Judge: `gemini/gemini-3.1-flash-lite`, free tier, a **different provider** from the answer
  models, as CLAUDE.md requires (`common/llm.py` refuses a judge on the synthesizer's provider).
- Embeddings stay on `mistral/mistral-embed` (FAQ index built with it).
- 2 runs per item instead of 5: the judge's free quota is 500 requests a day; 100 items × 2 runs
  for two agents fits in a day, 5 runs do not. Every item is cached on disk and the cache key
  includes every model, so a quota cut resumes and a model change recomputes.

## Consequences

- Results before 2026-12-05 (other models) are not comparable with later ones; the frozen
  `results/baseline.json` still uses the old models, so the "REGRESSION" lines printed by the
  runner against it are not meaningful for the current models. Comparisons are made between
  runs with identical `models` (`scripts/graph_vs_baseline.py` refuses others).
- Variance estimates rest on 2 runs: the `std` values in the result files are indicative only.
- A judge quota cut stops an evaluation until the next day (it happened on 2026-12-06); the
  runner resumes from the cache.
