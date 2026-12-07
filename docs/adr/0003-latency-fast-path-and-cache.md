# ADR 0003: Latency — account rate cap, fast path v2, query-embedding cache

Status: accepted (fast path off by default in production until switched on with the
`GRAPH_FAST_PATH` GitHub variable). Supporting files: `results/load_test.json`,
`results/load_test_fast.json`, `results/load_test_fast_cache.json`,
`results/load_test_fast2.json`, `results/cost_latency_load_fast_cache.json`,
`results/cost_latency_load_fast2.json`, `results/2026-12-06_graph.json`,
`results/2026-12-06_graph-fast.json`, `results/2026-12-07_graph-fast2.json`.
Numbers: `docs/SUMMARY.md` ("Latency under load", "Answer quality"), generated from these files.

## Context

The first load test (20 simulated users) showed a very high p95 with no failure. The request rate
settled at the requests-per-minute cap of our own limiter in `common/llm.py`, divided by the model
calls per question: requests were queueing behind our cap, not failing.

## Decisions, in the order they were measured

1. **Rate cap set from the provider account** (`OPENAI_RPM`): the cap had been set far below the
   account's limit. Configuration only.
2. **Fast path** (`GRAPH_FAST_PATH=true`, `agent/graph.py`): the input guard runs concurrently with
   the first routing call (the routing result is dropped when the guard refuses, so nothing acts on
   a blocked message), and the graph skips the second routing call when the account data is
   already in.
3. **Query-embedding cache** (`common/llm.embed_query`, LRU per model): the per-step latencies
   (`by_step`) showed the FAQ embedding call queueing behind the embedding provider's cap. A cached
   vector is the one the provider returned for the same text and model, so retrieval is unchanged.

## What the evaluation caught

Version 1 of the fast path also skipped the second routing call after a FAQ-only first step. The
re-evaluation (`results/2026-12-06_graph-fast.json`) showed a drop in SQL execution accuracy:
questions that need both the FAQ and the customer's data were often routed to the FAQ first, and
the second routing call is what added the account query. Version 2 (`FAST_PATH_FINAL`) keeps that
second call after a FAQ-only step; its evaluation (`results/2026-12-07_graph-fast2.json`) recovers
most of the gap, at the cost of part of the latency gain (compare the last two rows of the load
table). Part of the remaining gap is run-to-run variance of SQL generation: within the default
graph's own two runs, the generated SQL text differs for many questions.

## Trade-off accepted

- Lower p95 under load, with SQL accuracy slightly below the default graph and within the spread
  seen between runs; refusals unchanged. The production default keeps the measured default graph
  until the fast path is switched on deliberately.
- The cache hit rate in the load test is high because Locust replays the test set's questions;
  it is reported next to the p95 and is an upper bound for real traffic.
- The remaining time is mostly SQL generation (`llm.sql` in `by_step`): next levers are a faster
  model for that role, validated by the same evaluation, and streaming for time-to-first-token.
