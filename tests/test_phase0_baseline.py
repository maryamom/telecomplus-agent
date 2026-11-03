import itertools
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path

import openpyxl
import psycopg
import pytest
from pydantic import ValidationError

from common import llm
from common.contracts import FaqPassage, QueryResult
from common.settings import get_settings
from data.load_postgres import DEFAULT_RAW_DIR, load_all
from evals import phase0_baseline as phase0
from tests.conftest import FakeLLM

HEADER = ["Question", "Réponse Attendue", "Difficulté", "Source de Données", "Explication"]
QUESTION = phase0.EvalQuestion(
    id="q01",
    question="Quels modes de paiement acceptez-vous ?",
    expected_answer="Carte bancaire, prélèvement, virement et PayPal.",
    difficulty="Facile",
    data_source="RAG - FAQ Facturation",
)


MODELS = {"synthesizer": "mistral/mistral-large-latest", "judge": "groq/openai/gpt-oss-120b"}


class FakeToolbox:
    def search_faq(self, query: str) -> list[FaqPassage]:
        return []

    def run_sql(self, query: str) -> QueryResult:
        return QueryResult(sql=query)


def ticking_clock(step: float) -> Callable[[], float]:
    counter = itertools.count()
    return lambda: next(counter) * step


def item(
    item_id: str, score: int, latency_ms: float, difficulty: str = "Facile"
) -> phase0.ItemResult:
    return phase0.ItemResult(
        id=item_id,
        cache_key="k",
        question="q",
        difficulty=difficulty,
        data_source="s",
        customer_id=1,
        answer="a",
        sources=[],
        agent_error=None,
        score=score,
        judge_reason="r",
        latency_ms=latency_ms,
        cost_usd=0.002,
        llm_calls=2,
        calls_without_price=0,
        judge_cost_usd=0.001,
    )


def write_sheet(path: Path, rows: list[list[object]]) -> Path:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    return path


# --- questions ---


def test_load_questions_reads_rows_and_skips_blank_ones(tmp_path: Path) -> None:
    path = write_sheet(
        tmp_path / "q.xlsx",
        [
            HEADER,
            [" Q1 ? ", "A1", "Facile", "RAG", "x"],
            [None, None, None, None, None],
            ["Q2 ?", "A2", "Moyen", "SQL", "y"],
        ],
    )

    questions = phase0.load_questions(path)

    assert [(q.id, q.question, q.difficulty) for q in questions] == [
        ("q01", "Q1 ?", "Facile"),
        ("q02", "Q2 ?", "Moyen"),
    ]


def test_load_questions_rejects_a_sheet_without_expected_columns(tmp_path: Path) -> None:
    path = write_sheet(tmp_path / "q.xlsx", [["Question", "Answer"], ["Q1", "A1"]])

    with pytest.raises(ValueError, match="missing columns"):
        phase0.load_questions(path)


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("Je m'appelle Jean Bertrand. Ai-je un ticket ?", "Jean Bertrand"),
        ("je m'appelle Pierre Richard, combien dois-je ?", "Pierre Richard"),
        ("Quels modes de paiement acceptez-vous ?", None),
    ],
)
def test_customer_name(question: str, name: str | None) -> None:
    assert phase0.customer_name(question) == name


def test_cache_key_changes_with_the_expected_answer_and_the_models() -> None:
    changed = QUESTION.model_copy(update={"expected_answer": "autre"})
    key = phase0.cache_key(QUESTION, MODELS)

    assert phase0.cache_key(changed, MODELS) != key
    assert phase0.cache_key(QUESTION, {**MODELS, "synthesizer": "mistral/other"}) != key


# --- percentile ---


def test_percentile_interpolates_between_ranks() -> None:
    values = [40.0, 10.0, 30.0, 20.0, 50.0]

    assert phase0.percentile(values, 50) == 30.0
    assert phase0.percentile(values, 95) == pytest.approx(48.0)
    assert phase0.percentile([7.0], 95) == 7.0


@pytest.mark.parametrize(("values", "q"), [([], 50), ([1.0], 101)])
def test_percentile_rejects_bad_input(values: list[float], q: float) -> None:
    with pytest.raises(ValueError):
        phase0.percentile(values, q)


# --- one question ---


def test_run_item_answers_judges_and_measures(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.litellm, "completion_cost", lambda **_: 0.01)
    fake_llm.script(
        "Carte, prélèvement, virement, PayPal.", phase0.JudgeVerdict(score=2, reason="ok")
    )

    result = phase0.run_item(QUESTION, 4, FakeToolbox(), MODELS, clock=ticking_clock(1.5))

    assert result.answer == "Carte, prélèvement, virement, PayPal."
    assert result.score == 2
    assert result.customer_id == 4
    assert result.latency_ms == 1500.0
    assert result.llm_calls == 1
    assert result.cost_usd == pytest.approx(0.01)
    assert result.judge_cost_usd == pytest.approx(0.01)
    assert fake_llm.calls[1]["model"] == "groq/openai/gpt-oss-120b"
    assert "Carte, prélèvement, virement, PayPal." in fake_llm.calls[1]["messages"][1]["content"]


def test_run_item_counts_calls_without_price(fake_llm: FakeLLM) -> None:
    fake_llm.script("réponse", phase0.JudgeVerdict(score=1, reason="partiel"))

    result = phase0.run_item(QUESTION, 1, FakeToolbox(), MODELS)

    assert result.cost_usd == 0
    assert result.calls_without_price == 1


def test_agent_failure_scores_zero_without_judging(fake_llm: FakeLLM) -> None:
    fake_llm.script(llm.ToolTurn())  # empty turn: the agent raises LLMResponseError

    result = phase0.run_item(QUESTION, 1, FakeToolbox(), MODELS)

    assert result.score == 0
    assert result.answer is None
    assert result.agent_error is not None and result.agent_error.startswith("LLMResponseError")
    assert len(fake_llm.calls) == 1


def test_unparsable_judge_output_is_an_error_not_a_score(fake_llm: FakeLLM) -> None:
    fake_llm.script("réponse", '{"score": 5, "reason": "trop"}')

    with pytest.raises(ValidationError):
        phase0.run_item(QUESTION, 1, FakeToolbox(), MODELS)


def test_rate_limit_in_the_agent_is_raised(fake_llm: FakeLLM) -> None:
    error = llm.litellm.RateLimitError(message="429", llm_provider="mistral", model="m")
    fake_llm.script(*[error] * 10)

    with pytest.raises(llm.litellm.RateLimitError):
        phase0.run_item(QUESTION, 1, FakeToolbox(), MODELS)


def test_provider_error_is_raised_not_scored(fake_llm: FakeLLM) -> None:
    # e.g. HTTP 403 "model not available in your subscription tier": not the agent's fault.
    error = llm.litellm.APIError(
        status_code=403, message="tier_not_allowed", llm_provider="mistral", model="m"
    )
    fake_llm.script(error)

    with pytest.raises(llm.litellm.APIError):
        phase0.run_item(QUESTION, 1, FakeToolbox(), MODELS)


# --- cache and summary ---


def test_cache_round_trip_and_stale_entries(tmp_path: Path) -> None:
    cached = item("q01", 2, 100.0).model_copy(
        update={"cache_key": phase0.cache_key(QUESTION, MODELS)}
    )
    phase0.save_cached(tmp_path, cached)

    assert phase0.load_cached(tmp_path, QUESTION, MODELS) == cached
    changed = QUESTION.model_copy(update={"question": "Autre question ?"})
    assert phase0.load_cached(tmp_path, changed, MODELS) is None
    other_model = {**MODELS, "synthesizer": "mistral/mistral-small-latest"}
    assert phase0.load_cached(tmp_path, QUESTION, other_model) is None
    assert phase0.load_cached(tmp_path / "missing", QUESTION, MODELS) is None


def test_summarize_reports_score_cost_and_latency() -> None:
    items = [item("q01", 2, 100.0), item("q02", 1, 300.0, "Moyen"), item("q03", 0, 200.0)]

    result = phase0.summarize(items, {"synthesizer": "m"}, date(2026, 11, 3))

    assert result["date"] == "2026-11-03"
    assert result["n_questions"] == 3
    assert result["score"] == 1.0
    assert result["score_by_difficulty"] == {
        "Facile": {"mean": 1.0, "n": 2},
        "Moyen": {"mean": 1.0, "n": 1},
    }
    assert result["cost_per_question_usd"] == pytest.approx(0.002)
    assert result["p50_ms"] == 200.0
    assert result["p95_ms"] == 290.0
    assert "cache_key" not in result["questions"][0]
    assert "not human labels" in result["grader"]


def test_summarize_needs_items() -> None:
    with pytest.raises(ValueError):
        phase0.summarize([], {}, date(2026, 11, 3))


# --- database ---


needs_raw_data = pytest.mark.skipif(
    not DEFAULT_RAW_DIR.is_dir(), reason="data/raw is not in git: copy the course files first"
)


@pytest.fixture(scope="module")
def admin_conn() -> Iterator[psycopg.Connection[tuple[object, ...]]]:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        load_all(conn, DEFAULT_RAW_DIR, settings.database_url_ro)
        yield conn


@needs_raw_data
@pytest.mark.db
def test_find_customer_by_name(admin_conn: psycopg.Connection[tuple[object, ...]]) -> None:
    assert phase0.find_customer(admin_conn, "Jean Bertrand") == 1
    assert phase0.find_customer(admin_conn, "bertrand jean") == 1


@needs_raw_data
@pytest.mark.db
def test_find_customer_rejects_an_unknown_name(
    admin_conn: psycopg.Connection[tuple[object, ...]],
) -> None:
    with pytest.raises(LookupError):
        phase0.find_customer(admin_conn, "Personne Inconnue")
