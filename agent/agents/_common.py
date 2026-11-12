"""Helpers shared by the specialist agents."""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from agent.state import GraphState

MAX_PREVIOUS = 3


def last_question(state: GraphState) -> str:
    """Text of the latest customer message, or "" when there is none."""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


def _last_human_index(state: GraphState) -> int:
    messages = state.get("messages", [])
    return max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)


def history_text(state: GraphState) -> str:
    """Earlier turns of the conversation as plain text ("" on the first turn)."""
    earlier = state.get("messages", [])[: _last_human_index(state)]
    return "\n".join(
        f"{'Customer' if isinstance(m, HumanMessage) else 'Assistant'}: {m.text}"
        for m in earlier
        if isinstance(m, HumanMessage | AIMessage) and m.text
    )


def contextual_question(state: GraphState) -> str:
    """Latest question, with the earlier customer questions when there are some.

    Lets a follow-up such as "and last month?" reach a tool with its subject. Assistant answers
    are left out: only the customer's own words go to the tools.
    """
    question = last_question(state)
    earlier = [
        m.text
        for m in state.get("messages", [])[: _last_human_index(state)]
        if isinstance(m, HumanMessage) and m.text
    ]
    if not earlier:
        return question
    previous = " | ".join(earlier[-MAX_PREVIOUS:])
    return f"Previous questions: {previous}\nCurrent question: {question}"


def result_update(name: str, value: dict[str, Any]) -> dict[str, Any]:
    """State update that stores one agent's result and counts the step."""
    return {"step_count": 1, "results": {name: value}}
