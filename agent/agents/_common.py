"""Helpers shared by the specialist agents."""

from typing import Any

from langchain_core.messages import HumanMessage

from agent.state import GraphState


def last_question(state: GraphState) -> str:
    """Text of the latest customer message, or "" when there is none."""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message.text
    return ""


def result_update(name: str, value: dict[str, Any]) -> dict[str, Any]:
    """State update that stores one agent's result and counts the step."""
    return {"step_count": 1, "results": {name: value}}
