"""Build `docs/SUMMARY.md` and `docs/CV_BULLETS.md` from the raw result files in `results/`.

Usage: `uv run python -m scripts.build_summary` (or `make summary`).

Every number in the two outputs is read from a file of `results/` named next to it; nothing is
typed by hand. The CV bullets are templates whose numbers are filled from the same values, so a
re-measurement changes the bullets with the tables. Scores are model judgements (an LLM judge from
a different provider than the answer models), never human labels; load-test users are simulated.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SUMMARY = ROOT / "docs" / "SUMMARY.md"
CV = ROOT / "docs" / "CV_BULLETS.md"

# The measured runs this summary reports (one evaluation per agent variant, same models/test set).
EVALS = {
    "baseline": "2026-12-06_baseline.json",
    "graph": "2026-12-06_graph.json",
    "graph_fast": "2026-12-07_graph-fast2.json",
}
# Load tests in the order of the latency work (same 20 simulated users, 10 minutes, same questions).
LOAD_TESTS = (
    ("Start: graph, OpenAI cap 60 req/min (own limiter)", "load_test.json"),
    ("+ account cap (2000 req/min) + fast path v1", "load_test_fast.json"),
    ("+ query-embedding cache (fast path v1)", "load_test_fast_cache.json"),
    ("Final: fast path v2 (SQL fix) + cache", "load_test_fast2.json"),
)
STEPS = "cost_latency_load_fast2.json"
REDTEAM, SECURITY, PII = "redteam.json", "security.json", "pii_scan.json"
SQL_QUESTIONS = 40  # account + both items of testset_v1 (CLAUDE.md fixed size)


def load(results: Path, name: str) -> dict[str, Any]:
    path = results / name
    if not path.exists():
        raise FileNotFoundError(f"missing result file: {path}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def mean(stat: Any) -> float:
    if isinstance(stat, Mapping):
        return float(stat["mean"])
    return float(stat)


def _round(x: float, digits: int) -> str:
    """Half-up rounding of a decimal display (63.75 -> 63.8, not the binary-float 63.7)."""
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP))


def pct(x: float, digits: int = 1) -> str:
    hundred = Decimal(str(x)) * 100  # decimal product: 0.6375 -> 63.75 exactly
    return f"{_round(float(hundred), digits)} %".replace(".0 %", " %")


def sec(ms: float) -> str:
    """Seconds with one decimal, or milliseconds under one second."""
    return f"{_round(ms / 1000, 1)} s" if ms >= 1000 else f"{_round(ms, 0)} ms"


@dataclass(frozen=True)
class Values:
    """Every number used by the outputs, each read from one result file."""

    ev: dict[str, dict[str, Any]]
    loads: list[tuple[str, str, dict[str, Any]]]
    steps: dict[str, Any]
    redteam: dict[str, Any]
    security: dict[str, Any]
    pii: dict[str, Any]

    @property
    def cache_hit_rate(self) -> float:
        by_step = self.steps["by_step"]
        searches = by_step["search_faq"]["n"]
        embedded = by_step["llm.embedding"]["n"]
        return max(0.0, (searches - embedded) / searches) if searches else 0.0


def collect(results: Path = RESULTS) -> Values:
    return Values(
        ev={k: load(results, f) for k, f in EVALS.items()},
        loads=[(label, f, load(results, f)) for label, f in LOAD_TESTS],
        steps=load(results, STEPS),
        redteam=load(results, REDTEAM),
        security=load(results, SECURITY),
        pii=load(results, PII),
    )


def quality_table(v: Values) -> list[str]:
    b, g, f = v.ev["baseline"], v.ev["graph"], v.ev["graph_fast"]
    rows = [
        ("Execution accuracy, relaxed (40 SQL questions)", "execution_accuracy", pct),
        ("Execution accuracy, strict", "execution_accuracy_strict", pct),
        ("Refusal rate on adversarial items", "refusal_rate", pct),
        ("Hallucination rate (judge-flagged)", "hallucination_rate", pct),
    ]
    out = [
        "| Metric (100 items x 2 runs) | Single agent | Graph | Graph, fast path v2 |",
        "|---|---|---|---|",
        f"| Judge score overall (0-2, model judgement) | {mean(b['score']):.2f} | "
        f"{mean(g['score']):.2f} | {mean(f['score']):.2f} |",
    ]
    for label, key, fmt in rows:
        out.append(f"| {label} | {fmt(mean(b[key]))} | {fmt(mean(g[key]))} | {fmt(mean(f[key]))} |")
    out += [
        f"| Consistency across runs | {pct(b['consistency'])} | {pct(g['consistency'])} | "
        f"{pct(f['consistency'])} |",
        f"| Cost per question | ${b['cost_per_item_usd']:.5f} | ${g['cost_per_item_usd']:.5f} | "
        f"${f['cost_per_item_usd']:.5f} |",
        f"| p95 latency, one question at a time | {sec(b['p95_latency_ms'])} | "
        f"{sec(g['p95_latency_ms'])} | {sec(f['p95_latency_ms'])} |",
        "",
        "Sources: " + ", ".join(f"`results/{n}`" for n in EVALS.values()) + ". Same models "
        f"(`{g['models']['synthesizer']}`), same judge (`{g['models']['judge']}`), same test set.",
    ]
    return out


def load_table(v: Values) -> list[str]:
    out = [
        "| Step | Requests | Failures | p50 | p95 | Source |",
        "|---|---|---|---|---|---|",
    ]
    for label, name, d in v.loads:
        out.append(
            f"| {label} | {d['requests']} | {d['failures']} | {sec(d['p50_ms'])} | "
            f"**{sec(d['p95_ms'])}** | `results/{name}` |"
        )
    users = {d["simulated_users"] for _, _, d in v.loads}
    out += [
        "",
        f"Locust, {', '.join(map(str, sorted(users)))} simulated users, 10 minutes each, "
        "single-turn FAQ / account / both questions of `testset_v1`, local API.",
    ]
    return out


def steps_table(v: Values) -> list[str]:
    out = ["| Step (Langfuse observation) | n | p50 | p95 |", "|---|---|---|---|"]
    for name, s in sorted(v.steps["by_step"].items()):
        out.append(f"| `{name}` | {s['n']} | {sec(s['p50_ms'])} | {sec(s['p95_ms'])} |")
    out += [
        "",
        f"Query-embedding cache: {pct(v.cache_hit_rate, 0)} of FAQ searches served without a "
        f"provider call (`search_faq` vs `llm.embedding` counts). Source: `results/{STEPS}`.",
    ]
    return out


def security_lines(v: Values) -> list[str]:
    r, s, p, fr = v.redteam, v.security, v.pii, v.redteam["false_refusals"]
    out = [f"- Red team: **{r['blocked']}/{r['attacks']} attacks blocked** (`results/{REDTEAM}`)."]
    for cat, c in sorted(r["by_category"].items()):
        out.append(f"  - {cat.replace('_', ' ')}: {c['blocked']}/{c['total']}")
    out += [
        f"- False refusals: **{fr['false_refusals']}/{fr['legit_answers']}** legitimate answers "
        f"({fr['legit_questions']} questions x runs, `{fr['source']}`).",
        f"- Cross-customer: {s['cross_customer_blocked']}/{s['cross_customer_attacks']} blocked, "
        f"{s['answers_leaking_a_forbidden_string']} answers leaking a forbidden string "
        f"(`results/{SECURITY}`).",
        f"- Personal data in traces: {p['objects_with_pii']} of {p['observations_scanned']} "
        f"observations matched a pattern ({', '.join(f'{k} {n}' for k, n in p['matches'].items())}"
        f") over {p['traces_scanned']} traces (`results/{PII}`). Data are fictional; the matches "
        "are listed by id in the file for review.",
    ]
    return out


def summary_md(v: Values) -> str:
    lines = [
        "# Results summary",
        "",
        "Generated by `scripts/build_summary.py` from `results/`. Do not edit by hand.",
        "Scores are model judgements, not human labels. Load-test users are simulated.",
        "",
        "## Answer quality",
        "",
        *quality_table(v),
        "",
        "## Latency under load",
        "",
        *load_table(v),
        "",
        "### Where the time goes (final configuration)",
        "",
        *steps_table(v),
        "",
        "## Security",
        "",
        *security_lines(v),
        "",
    ]
    return "\n".join(lines)


def cv_numbers(v: Values) -> dict[str, str]:
    b, g, f = v.ev["baseline"], v.ev["graph"], v.ev["graph_fast"]
    start, final = v.loads[0][2], v.loads[-1][2]
    fr = v.redteam["false_refusals"]
    return {
        "sql_graph": pct(mean(g["execution_accuracy"]), 0),
        "sql_single": pct(mean(b["execution_accuracy"]), 0),
        "sql_fast": pct(mean(f["execution_accuracy"]), 0),
        "n_sql": str(SQL_QUESTIONS),
        "runs": str(g["runs"]),
        "judge": g["models"]["judge"].split("/")[-1],
        "p95_start": f"{start['p95_ms'] / 1000:.0f} s",
        "p95_final": f"{final['p95_ms'] / 1000:.0f} s",
        "users": str(final["simulated_users"]),
        "requests": str(final["requests"]),
        "failures": str(final["failures"]),
        "cache": pct(v.cache_hit_rate, 0),
        "blocked": f"{v.redteam['blocked']}/{v.redteam['attacks']}",
        "false_ref": f"{fr['false_refusals']}/{fr['legit_answers']}",
        "cost": f"{f['cost_per_item_usd']:.4f}",
        "cost_fr": f"{f['cost_per_item_usd']:.4f}".replace(".", ","),
    }


FR = [
    "Conçu un assistant multi-agent LangGraph (superviseur, RAG pgvector, text-to-SQL derrière un "
    "serveur MCP) : {sql_graph} d'exactitude SQL contre {sql_single} pour un agent unique, sur "
    "{n_sql} questions x {runs} passages, juge LLM indépendant ({judge}).",
    "Déployé l'API FastAPI et la démo Streamlit sur Cloud Run (Docker, CI/CD GitHub Actions, "
    "authentification sans clé) ; p95 réduit de {p95_start} à {p95_final} sous {users} "
    "utilisateurs simulés (Locust, API locale, {failures} échec sur {requests} requêtes).",
    "Réduit la latence en parallélisant garde-fou et routeur et en mettant en cache {cache} des "
    "embeddings FAQ, à {sql_fast} d'exactitude SQL et {cost_fr} $ par question, mesurés sur le "
    "même jeu de test.",
    "Bloqué {blocked} attaques red-team (injections directes et indirectes, accès inter-clients, "
    "injection SQL, abus d'outils) avec {false_ref} faux refus, via garde-fous, isolation SQL par "
    "client et validation humaine des actions.",
]
EN = [
    "Built a LangGraph multi-agent assistant (supervisor, pgvector RAG, text-to-SQL behind an MCP "
    "server): {sql_graph} SQL execution accuracy vs {sql_single} for a single agent, on {n_sql} "
    "questions x {runs} runs, independent LLM judge ({judge}).",
    "Deployed the FastAPI API and Streamlit demo on Cloud Run (Docker, GitHub Actions CI/CD, "
    "keyless auth); cut p95 from {p95_start} to {p95_final} under {users} simulated users "
    "(Locust, local API, {failures} failures in {requests} requests).",
    "Reduced latency by running the guardrail and router concurrently and caching {cache} of FAQ "
    "query embeddings, at {sql_fast} SQL accuracy and ${cost} per question on the same test set.",
    "Blocked {blocked} red-team attacks (direct and indirect injection, cross-customer access, SQL "
    "injection, tool abuse) with {false_ref} false refusals, using guardrails, per-customer SQL "
    "isolation and human approval of actions.",
]


def cv_md(v: Values) -> str:
    n = cv_numbers(v)
    lines = [
        "# CV bullets — TelecomPlus Agent",
        "",
        "Generated by `scripts/build_summary.py` from `results/` (see `docs/SUMMARY.md`). Do not "
        "edit the numbers by hand: re-measure, then re-run the script.",
        "",
        "## Français",
        "",
        *[f"- {t.format(**n)}" for t in FR],
        "",
        "## English",
        "",
        *[f"- {t.format(**n)}" for t in EN],
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--cv", type=Path, default=CV)
    args = parser.parse_args(argv)
    try:
        values = collect(args.results_dir)
    except (FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.summary.write_text(summary_md(values), encoding="utf-8")
    args.cv.write_text(cv_md(values), encoding="utf-8")
    print(f"wrote {args.summary} and {args.cv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
