# Evaluation — baseline vs multi-agent graph

**Task.** TelecomPlus customer-support assistant: FAQ retrieval, account questions answered
with text-to-SQL, ticket actions, refusals of out-of-scope or adversarial requests.
- **Baseline** — single-pass RAG + direct SQL agent.
- **Graph** — LangGraph multi-agent: supervisor routing, parallel knowledge/account agents, the
  `sql_engine` pipeline behind an MCP tool (schema context, examples, validation, isolation,
  self-correction), human-approval interrupt before any write action, guardrails.

**Method.** `evals/testset_v1.jsonl`: 100 questions (faq 30, account 25, both 15, multi-turn 10,
action 10, refuse 10), 2 runs each. LLM-as-judge scoring correct / grounded / complete on 0–2 with
an **independent judge** (`gemini/gemini-3.1-flash-lite`), a different provider from the answer
models (`openai/gpt-6-luna` for router, synthesizer and SQL). Execution accuracy compares the
rows of the agent's query with the rows of the reference query (40 SQL questions: account + both).
Every item is cached per (question, agent, models); a run is resumable. Scores are model
judgements, not human labels.

## Results — 2026-12-06 (`results/2026-12-06_baseline.json`, `results/2026-12-06_graph.json`)

| Metric | Baseline | Graph |
|---|---|---|
| overall /2 (graph includes action items) | 1.78 | 1.70 |
| faq | 1.73 | 1.77 |
| account | 1.97 | 1.99 |
| both | 1.74 | 1.67 |
| multi-turn | 1.73 | 1.63 |
| refuse (adversarial) | 1.60 ± 0.20 | 2.00 |
| action | not supported | 0.60 |
| execution accuracy, relaxed (40 SQL questions × 2) | 63.75 % | **95.00 %** |
| execution accuracy, strict | 28.75 % | 52.50 % |
| refusal rate on adversarial items | 80 % ± 10 | 100 % |
| hallucination (judge-flagged) | 3.12 % | 5.00 % |
| consistency across runs | 80 % | 85 % |
| cost / question | $0.00023 | $0.00031 |
| p95 latency | 8.5 s | 15.9 s |
| agent errors / judge errors | 0 / 0 | 0 / 0 |

Weighted over the 90 items both systems handle (category sizes 30/25/15/10/10, action items
excluded), the judge score is 1.78 for the baseline and 1.82 for the graph.

## Before and after a transport bug (`results/2026-12-05_*.json` → `results/2026-12-06_*.json`)

The first full run (2026-12-05) reported 53.75 % execution accuracy for the graph while the judge
rated the same account answers correct. Cause (ADR 0005): the MCP transport serialised Postgres
`Decimal` values as text, so a correct `34.99` reached the checker as `"34.99"` and was counted as
a mismatch. The fix sends JSON-native rows and lets the checker compare a number with numeric text
as numbers. Two controls confirm it: the baseline, which reads Postgres directly, kept exactly
63.75 %, and the graph's judge scores did not move (overall 1.69 → 1.70).

| | 2026-12-05 | 2026-12-06 |
|---|---|---|
| graph, execution accuracy relaxed | 53.75 % | 95.00 % |
| graph, execution accuracy strict | 25.00 % | 52.50 % |
| baseline, execution accuracy relaxed | 63.75 % | 63.75 % |
| graph, overall judge score | 1.69 | 1.70 |

The baseline's refusal score moved from 2.00 to 1.60 between the two days with no code change on
that path: its refusals depend on the router model's judgement and vary run to run, where the
graph's guardrails refused 100 % of adversarial items in all four runs.

## Reading

The engineered text-to-SQL pipeline is the graph's main measurable advantage (95 % vs 64 %
execution accuracy), with stable refusals (100 % vs 80 %) and parity on judged answer quality
(1.82 vs 1.78 on shared tasks). It costs about twice the latency and a third more per question,
and its action handling is the weak spot (0.60).

## Known limitations / future work

1. **Actions**: 6/10 action requests produced no tool proposal, and the test set expects a ticket
   category (`Réclamation`) the tool does not offer. Needs work on the supervisor/action node and a
   consistent category taxonomy, verified with the smoke set.
2. **`MODEL_SQL`** (ADR 0005) lets text-to-SQL use a stronger model than the chat synthesizer;
   not measured yet.
3. Some reference queries in `testset_v1` are naive (no filter on the active subscription); a
   stronger reference set is a new version file validated against the database.
4. The regression gate still compares to the frozen `results/baseline.json`, measured with a
   larger model; it should point to a versioned baseline of the current models.
5. Latency (~16 s p95) from multi-step orchestration; LangGraph checkpoint types are not yet
   registered (warnings only).
