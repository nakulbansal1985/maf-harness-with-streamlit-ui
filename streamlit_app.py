"""Streamlit 1.59 UI for the Microsoft Agent Framework harness.

Run with:

    streamlit run streamlit_app.py
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from pathlib import Path
from typing import Any

import streamlit as st
from agent_framework import Content, Message

from agent_harness import (
    APPROVAL_CHOICES,
    AgentHarness,
    HarnessActivity,
    TokenUsage,
)


APP_DIR = Path(__file__).resolve().parent
APP_TITLE = "Agent Framework harness"


def _initialize_state() -> None:
    """Initialize all per-browser-tab state in one place."""
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_approvals", [])
    st.session_state.setdefault("pending_agent_message", None)
    st.session_state.setdefault("total_input_tokens", 0)
    st.session_state.setdefault("total_output_tokens", 0)
    st.session_state.setdefault("harness_error", None)

    if "harness" not in st.session_state:
        try:
            st.session_state.harness = AgentHarness(app_dir=APP_DIR)
        except Exception as exc:
            st.session_state.harness = None
            st.session_state.harness_error = f"{type(exc).__name__}: {exc}"


def _reset_conversation() -> None:
    harness: AgentHarness | None = st.session_state.get("harness")
    st.session_state.messages = []
    st.session_state.pending_approvals = []
    st.session_state.pending_agent_message = None
    st.session_state.total_input_tokens = 0
    st.session_state.total_output_tokens = 0
    if harness is not None:
        harness.reset_session()


def _render_token_totals(placeholder: Any) -> None:
    """Render the current conversation's cumulative token counts."""
    placeholder.empty()
    with placeholder.container(border=True):
        st.caption("Conversation tokens")
        input_column, output_column = st.columns(2)
        input_column.metric(
            "Input",
            f"{st.session_state.total_input_tokens:,}",
        )
        output_column.metric(
            "Output",
            f"{st.session_state.total_output_tokens:,}",
        )


def _activity_record(activity: HarnessActivity) -> dict[str, str]:
    return {"label": activity.label, "body": activity.body}


def _write_status_event(
    status: Any,
    event: dict[str, str],
    event_count: int,
) -> None:
    status.markdown(f"**{event['label']}**")
    if event["body"]:
        status.code(event["body"], language="json")
    status.update(label=f"Harness activity ({event_count})", state="running")


def _stream_text(
    agent_input: str | list[Message],
    events: list[dict[str, str]],
    approvals: list[Content],
    text_chunks: list[str],
    usage: list[TokenUsage | None],
    status: Any,
) -> Generator[str, None, None]:
    """Provide a synchronous generator directly to st.write_stream."""
    harness: AgentHarness = st.session_state.harness

    for item in harness.stream(agent_input):
        if item.kind == "text":
            text = str(item.value)
            text_chunks.append(text)
            yield text
        elif item.kind == "activity":
            event = _activity_record(item.value)
            events.append(event)
            _write_status_event(status, event, len(events))
        elif item.kind == "approval":
            approvals.append(item.value)
        elif item.kind == "usage":
            usage[0] = item.value if isinstance(item.value, TokenUsage) else None


def _render_events(
    events: Iterable[dict[str, str]],
    *,
    failed: bool = False,
) -> None:
    events = list(events)
    if not events:
        return

    status = st.status(
        f"Harness activity ({len(events)})",
        expanded=failed,
        state="error" if failed else "complete",
        type="compact",
    )
    for event in events:
        status.markdown(f"**{event['label']}**")
        if event["body"]:
            status.code(event["body"], language="json")


def _render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"] or "_(No text response)_")
            _render_events(
                message.get("events", []),
                failed=message.get("failed", False),
            )


def _run_agent_turn(agent_input: str | list[Message]) -> None:
    events: list[dict[str, str]] = []
    approvals: list[Content] = []
    text_chunks: list[str] = []
    usage: list[TokenUsage | None] = [None]
    failed = False

    with st.chat_message("assistant"):
        status = st.status(
            "Harness is working...",
            expanded=True,
            state="running",
            type="compact",
        )
        try:
            response = st.write_stream(
                _stream_text(
                    agent_input,
                    events,
                    approvals,
                    text_chunks,
                    usage,
                    status,
                ),
                cursor=":material/more_horiz:",
            )
        except Exception as exc:
            failed = True
            error = f"{type(exc).__name__}: {exc}"
            error_event = {"label": "Agent run failed", "body": error}
            events.append(error_event)
            status.markdown(f"**Agent run failed**\n\n{error}")
            status.update(
                label="Harness run failed",
                state="error",
                expanded=True,
            )
            # st.write_stream does not return accumulated text after an error.
            response = "".join(text_chunks)
        else:
            label = (
                f"Harness activity ({len(events)})"
                if events
                else "Harness run complete"
            )
            status.update(label=label, state="complete", expanded=False)

    if not isinstance(response, str):
        response = "\n".join(str(item) for item in response)

    if usage[0] is not None:
        st.session_state.total_input_tokens += usage[0].input_tokens
        st.session_state.total_output_tokens += usage[0].output_tokens
        _render_token_totals(token_usage_placeholder)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "events": events,
            "failed": failed,
        }
    )
    st.session_state.pending_approvals = approvals


def _render_approval_form() -> None:
    requests: list[Content] = st.session_state.pending_approvals
    if not requests:
        return

    harness: AgentHarness = st.session_state.harness
    st.warning(
        "The agent is waiting for permission to use one or more tools.",
        icon=":material/admin_panel_settings:",
    )

    with st.form("tool_approvals", border=True):
        decisions: list[str] = []
        for index, request in enumerate(requests):
            tool_name = harness.tool_name(request)
            st.markdown(f"**{tool_name}**")

            arguments = harness.approval_arguments(request)
            if arguments:
                st.code(arguments, language="json")

            decisions.append(
                st.selectbox(
                    f"Decision for {tool_name}",
                    APPROVAL_CHOICES,
                    key=f"approval_{index}_{getattr(request, 'id', index)}",
                )
            )

        submitted = st.form_submit_button(
            "Continue agent",
            type="primary",
            icon=":material/play_arrow:",
        )

    if submitted:
        summary = "; ".join(
            f"{harness.tool_name(request)}: {decision}"
            for request, decision in zip(requests, decisions, strict=True)
        )
        st.session_state.messages.append(
            {
                "role": "user",
                "content": f"Tool approval - {summary}",
                "events": [],
                "failed": False,
            }
        )
        st.session_state.pending_approvals = []
        st.session_state.pending_agent_message = harness.build_approval_message(
            requests,
            decisions,
        )
        st.rerun()


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":material/smart_toy:",
    layout="centered",
)
_initialize_state()

with st.sidebar:
    st.header("Harness", divider="gray")
    st.caption("Microsoft Agent Framework / Streamlit 1.59")

    token_usage_placeholder = st.empty()
    _render_token_totals(token_usage_placeholder)

    st.button(
        "New conversation",
        icon=":material/add_comment:",
        on_click=_reset_conversation,
        width="stretch",
    )

    harness: AgentHarness | None = st.session_state.harness
    if harness is not None:
        with st.expander("Configuration"):
            st.write(f"Provider: {harness.provider_name}")
            st.write(f"Model: {harness.model_name or 'not set'}")
            st.caption("Settings are loaded from environment variables and .env.")

st.title(APP_TITLE)
st.caption(
    "A Streamlit front end for the experimental batteries-included harness agent."
)

if st.session_state.harness_error:
    st.error(
        "The harness could not be initialized. Check the model endpoint, deployment "
        "name, and Azure/OpenAI credentials.",
        icon=":material/error:",
    )
    with st.expander("Technical details"):
        st.code(st.session_state.harness_error)
    st.stop()

_render_history()

# Remove approval widgets before resuming the agent on the next rerun.
if st.session_state.pending_agent_message is not None:
    queued_message = st.session_state.pending_agent_message
    st.session_state.pending_agent_message = None
    _run_agent_turn([queued_message])

_render_approval_form()

prompt = st.chat_input(
    "Ask the harness agent to do something",
    key="harness_chat_input",
    disabled=bool(st.session_state.pending_approvals),
    submit_mode="disable",
)
if prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
            "events": [],
            "failed": False,
        }
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    _run_agent_turn(prompt)
    _render_approval_form()

