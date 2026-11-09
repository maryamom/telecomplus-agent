from litellm.exceptions import RateLimitError

from evals.judge import JudgeError, JudgeScores, judge_answer, mean_score
from tests.conftest import FakeLLM


def test_returns_scores(fake_llm: FakeLLM) -> None:
    fake_llm.script(JudgeScores(correct=2, grounded=1, complete=2, unsupported_claims=["x"]))
    result = judge_answer("Q?", "ref", "ans")
    assert isinstance(result, JudgeScores)
    assert (result.correct, result.grounded, result.complete) == (2, 1, 2)
    assert result.unsupported_claims == ["x"]
    assert mean_score(result) == 5 / 3


def test_prompt_contains_inputs(fake_llm: FakeLLM) -> None:
    fake_llm.script(JudgeScores(correct=0, grounded=0, complete=0))
    judge_answer("Question?", "Reference!", "Candidate.", "Evidence.")
    content = fake_llm.calls[0]["messages"][0]["content"]
    assert all(s in content for s in ("Question?", "Reference!", "Candidate.", "Evidence."))


def test_unparsable_output_is_error_not_score(fake_llm: FakeLLM) -> None:
    fake_llm.script("not json")
    result = judge_answer("Q?", "ref", "ans")
    assert isinstance(result, JudgeError)
    assert "ValidationError" in result.error


def test_out_of_range_score_is_error(fake_llm: FakeLLM) -> None:
    fake_llm.script('{"correct": 3, "grounded": 1, "complete": 1, "unsupported_claims": []}')
    assert isinstance(judge_answer("Q?", "ref", "ans"), JudgeError)


def test_api_failure_is_error(fake_llm: FakeLLM) -> None:
    fake_llm.script(RuntimeError("boom"))
    result = judge_answer("Q?", "ref", "ans")
    assert isinstance(result, JudgeError)
    assert "boom" in result.error
    assert not hasattr(result, "correct")


def test_exhausted_rate_limit_is_error(fake_llm: FakeLLM) -> None:
    err = RateLimitError("429", llm_provider="x", model="y")
    fake_llm.script(*[err] * 10)
    assert isinstance(judge_answer("Q?", "ref", "ans"), JudgeError)
