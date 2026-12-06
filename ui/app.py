"""Streamlit demo. Usage: `make ui` (API on API_URL, default :8000).

`make ui` runs `python -m streamlit` from the repository root, which puts the root on sys.path;
the bare `streamlit` command does not, and `import ui.client` would fail.
"""

import os
import uuid
from typing import Any

import streamlit as st

from common.contracts import ActionRequest, AgentAnswer
from common.settings import Settings
from ui.client import DISCLAIMER, ApiClient, UIError, format_sources, load_demo_customers, login
from ui.feedback import feedback_payload, send_feedback


def _client() -> ApiClient:
    return ApiClient(os.environ.get("API_URL", "http://localhost:8000"))


def _reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.pending = None


def _render_feedback(index: int, msg: dict[str, Any]) -> None:
    if msg.get("rating"):
        st.caption(f"Feedback sent: thumbs {msg['rating']}")
        return
    up, down, _ = st.columns([1, 1, 8])
    for column, label, rating in ((up, "👍", "up"), (down, "👎", "down")):
        if column.button(label, key=f"fb-{rating}-{index}"):
            try:
                payload = feedback_payload(rating, st.session_state.thread_id, index)  # type: ignore[arg-type]
                send_feedback(payload, Settings())
            except UIError as exc:
                st.error(str(exc))
                return
            msg["rating"] = rating
            st.rerun()


def _render_answer(index: int, msg: dict[str, Any]) -> None:
    st.markdown(msg["text"])
    if msg.get("sources"):
        with st.expander("Sources"):
            st.markdown(format_sources(msg["sources"]))
    if msg["role"] == "assistant":
        _render_feedback(index, msg)


def _show_login() -> None:
    try:
        customers = load_demo_customers()
    except UIError as exc:
        st.error(str(exc))
        return
    token = st.text_input("Demo token", type="password")
    if st.button("Log in"):
        try:
            st.session_state.customer_id = login(token, customers)
            st.session_state.token = token.strip()
        except UIError as exc:
            st.error(str(exc))
            return
        _reset_chat()
        st.rerun()


def _handle_answer(answer: AgentAnswer) -> None:
    st.session_state.messages.append(
        {"role": "assistant", "text": answer.text, "sources": answer.sources}
    )
    st.session_state.pending = answer.pending_action


def _show_pending(api: ApiClient, action: ActionRequest) -> None:
    st.warning(f"Pending action: **{action.tool}** with {action.args}")
    confirm, cancel = st.columns(2)
    for column, label, approve in ((confirm, "Confirm", True), (cancel, "Cancel", False)):
        if column.button(label, key=f"{label}-{action.id}"):
            st.session_state.pending = None
            try:
                answer = api.confirm(
                    st.session_state.customer_id,
                    st.session_state.thread_id,
                    approve,
                    st.session_state.get("token"),
                )
            except UIError as exc:
                st.error(str(exc))
                return
            _handle_answer(answer)
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="TelecomPlus assistant")
    st.title("TelecomPlus assistant")
    st.info(DISCLAIMER)
    if "customer_id" not in st.session_state:
        _show_login()
        return
    api = _client()
    with st.sidebar:
        st.write(f"Logged in as customer {st.session_state.customer_id}")
        if st.button("Log out"):
            del st.session_state["customer_id"]
            st.rerun()
    for index, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            _render_answer(index, msg)
    if st.session_state.get("pending"):
        _show_pending(api, st.session_state.pending)
    if prompt := st.chat_input("Ask about your account or our services"):
        st.session_state.messages.append({"role": "user", "text": prompt, "sources": []})
        try:
            answer = api.chat(
                st.session_state.customer_id,
                prompt,
                st.session_state.thread_id,
                st.session_state.get("token"),
            )
        except UIError as exc:
            st.error(str(exc))
        else:
            _handle_answer(answer)
        st.rerun()


main()
