# Monitoring: Langfuse dashboard

The project has no real users: the dashboard is built to be read during demos, evaluation runs and
simulated-user load tests. Any number quoted elsewhere comes from `results/` (see
`scripts/cost_latency.py` -> `results/cost_latency.json`), never from a screenshot typed by hand.

## What is recorded

Every LLM call and MCP tool call is traced. `common/tracing.py` adds to each trace:

| Field | Example | Use |
|---|---|---|
| tag `qtype:<type>` | `qtype:sql` | filter by question type |
| tag `route:<route>` | `route:account` | filter by agent route |
| tag `model:<alias>` | `model:synthesizer` | filter by role alias, not provider name |
| `user_id` / metadata `customer_hash` | `3f9a...` (12 hex chars) | group by customer without storing the raw id |
| score `user-feedback` | 1 or 0 | thumbs up / down from the UI (attached to the session) |

## Dashboard to build

Create one Langfuse dashboard named `TelecomPlus overview`. Use a 7-day window by default, and the
`qtype:`, `route:` and `model:` tags as filters on every panel.

### 1. Requests per day
- Panel: traces, count, grouped by day.
- Read it: shows activity and load tests as spikes. A flat zero on a day with a run means tracing
  broke (check keys and `tagged_trace`). Split by `route:` to see which agent gets the traffic.

### 2. Error rate
- Panel: traces with level `ERROR` divided by all traces, per day; add observation level `ERROR` count
  by observation name to find the failing step.
- Read it: a rise after a deploy points to a regression. A rise limited to one provider is usually a
  free-tier quota cut (HTTP 429) rather than a bug: check retries in `common/llm.py`. Guardrail refusals
  are not errors; do not count them here.

### 3. Cost per request
- Panel: total cost per trace, average, grouped by `qtype:` tag.
- Read it: SQL questions cost more than FAQ ones because they chain several calls (generate, repair,
  synthesize). A jump on one type means a prompt or retry loop grew. Free-tier calls may show a cost of
  zero or be missing; traces without cost are skipped by `scripts/cost_latency.py` and reported as
  `n_skipped`.

### 4. p95 latency
- Panel: trace latency, p50 and p95, per day and per `qtype:`.
- Read it: p50 is the typical wait; p95 is what the slowest 1 request in 20 sees. A p95 far above p50
  usually means retries with backoff after 429s, or a slow tool call. Open the slowest trace and look at
  the timeline to find the step.

### 5. Feedback (optional)
- Panel: score `user-feedback`, average per day.
- Read it: share of thumbs up. With very few ratings, do not read a trend into it.

## Reproducible numbers

Dashboards move with the window and the data. For any figure used in the README, run the
evaluation, then:

```
python scripts/cost_latency.py --from <run start ISO> --to <run end ISO> [--tag <tag>]
```

This writes `results/cost_latency.json` (cost per request, p50 and p95 latency in ms, overall and per
question type). Panels 3 and 4 should agree with it for the same window; a mismatch means the window or
tag filter differs.

## Limits

- Latency and cost include free-tier rate-limit waits, so they are not a production estimate.
- Feedback is attached to the session because the API does not return a trace id yet.
