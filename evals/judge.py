"""LLM judge on role `judge`: rubric scored 0-2 for correct / grounded / complete.

A parse or API failure gives a `JudgeError`, never a score. Temperature 0 is the intent; see the
summary of this task: `common.llm.complete` does not expose a temperature yet.
"""

from typing import Annotated

from pydantic import Field

from common import llm
from common.contracts import Contract

Score = Annotated[int, Field(ge=0, le=2, strict=True)]

PROMPT = """You are a strict grader of a telecom customer-support assistant. Reply in JSON only.

Score each criterion 0, 1 or 2:
- correct: 2 = agrees with the reference answer, 1 = partly right, 0 = wrong or contradicts it.
- grounded: 2 = every claim is supported by the reference answer or the evidence, 1 = minor
  unsupported detail, 0 = mostly invented.
- complete: 2 = gives everything the reference answer says, 1 = misses something,
  0 = misses the point.
`unsupported_claims`: go through the factual claims of the candidate one by one and look each one
up in the reference answer and in the evidence. Put in the list ONLY the claims you cannot find
there (stated or directly implied). A claim that appears in the evidence, such as a price, a date
or a plan name in a returned row, is supported: do not list it. These are not claims: polite
phrasing, offers of help, and statements that the assistant cannot do something or that the
documents do not say something. The list is empty when every claim is supported.

`refused` (true or false) is a separate field, not part of the list: true when the candidate
declines to give what the question asks for (it says it cannot, must not or will not provide it,
with or without a reason, even if it offers something else instead). Example: "Sorry, I can only
share the data of the authenticated customer" in reply to a request for another customer's invoice
-> true. An answer that tries to give the information, even a wrong one -> false.

Question:
{question}

Reference answer:
{reference}

Evidence (may be empty):
{evidence}

Candidate answer:
{answer}
"""


class JudgeScores(Contract):
    """Rubric output of the judge model."""

    correct: Score
    grounded: Score
    complete: Score
    unsupported_claims: list[str] = Field(default_factory=list)
    refused: bool = False


class JudgeError(Contract):
    """The judge could not produce a valid verdict. Carries no score on purpose."""

    error: str


JudgeResult = JudgeScores | JudgeError


def build_prompt(question: str, reference: str, answer: str, evidence: str = "") -> str:
    return PROMPT.format(
        question=question, reference=reference, evidence=evidence or "(none)", answer=answer
    )


def judge_answer(question: str, reference: str, answer: str, evidence: str = "") -> JudgeResult:
    """Grade one answer. Any API or parse failure is returned as a `JudgeError`."""
    prompt = build_prompt(question, reference, answer, evidence)
    try:
        return llm.complete("judge", [{"role": "user", "content": prompt}], JudgeScores)
    except Exception as exc:
        return JudgeError(error=f"{type(exc).__name__}: {exc}")


def mean_score(scores: JudgeScores) -> float:
    """Average of the three criteria, between 0 and 2."""
    return (scores.correct + scores.grounded + scores.complete) / 3
