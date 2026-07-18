"""Microsoft Agent Framework harness logic for the Streamlit application.

This module deliberately has no Streamlit dependency. It owns model client
configuration, the harness agent and session, the context-safe async runtime,
stream normalization, activity events, and tool approval responses.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import queue
import threading
from collections.abc import Generator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agent_framework import (
    Content,
    Message,
    create_always_approve_tool_response,
    create_always_approve_tool_with_arguments_response,
    create_harness_agent,
)
from dotenv import dotenv_values


DEFAULT_AGENT_INSTRUCTIONS = (
    "You are a capable assistant running inside a Streamlit application. "
    "Keep the user informed before lengthy work, use tools when useful, and "
    "give concise, actionable final answers."
)

APPROVAL_CHOICES = (
    "Approve this call",
    "Always approve this tool",
    "Always approve this tool with these arguments",
    "Deny",
)

StreamItemKind = Literal["text", "activity", "approval", "usage"]


@dataclass(frozen=True, slots=True)
class HarnessActivity:
    """A user-displayable event emitted while the harness is running."""

    label: str
    body: str = ""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Input and output token counts reported for one agent run."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class HarnessStreamItem:
    """One normalized item emitted by :meth:`AgentHarness.stream`."""

    kind: StreamItemKind
    value: str | HarnessActivity | TokenUsage | Content | None


class _AgentAsyncRuntime:
    """Run Agent Framework streams on one persistent async context.

    Streamlit converts async generators passed to st.write_stream into sync
    generators. Agent Framework telemetry uses ContextVars that must be created
    and reset in the same async context. This runtime owns that context and
    communicates with synchronous consumers through a queue.
    """

    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(
            target=self._run_event_loop,
            name="agent-framework-runtime",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def submit(
        self,
        agent: Any,
        agent_session: Any,
        agent_input: str | list[Message],
    ) -> tuple[queue.Queue[tuple[str, Any]], Future[None]]:
        updates: queue.Queue[tuple[str, Any]] = queue.Queue()
        future = asyncio.run_coroutine_threadsafe(
            self._produce(agent, agent_session, agent_input, updates),
            self._loop,
        )
        return updates, future

    @staticmethod
    async def _produce(
        agent: Any,
        agent_session: Any,
        agent_input: str | list[Message],
        updates: queue.Queue[tuple[str, Any]],
    ) -> None:
        try:
            stream = agent.run(
                agent_input,
                stream=True,
                session=agent_session,
            )
            async for update in stream:
                updates.put(("update", update))
            updates.put(("usage", await _usage_from_stream(stream)))
        except Exception as exc:
            updates.put(("error", exc))
        finally:
            updates.put(("done", None))


_runtime: _AgentAsyncRuntime | None = None
_runtime_lock = threading.Lock()


def _get_runtime() -> _AgentAsyncRuntime:
    """Lazily create one process-wide loop without sharing agent sessions."""
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = _AgentAsyncRuntime()
    return _runtime


def _load_configuration(env_file: Path) -> dict[str, str]:
    file_values = dotenv_values(env_file) if env_file.exists() else {}
    values = {
        key: value
        for key, value in file_values.items()
        if isinstance(value, str) and value
    }
    values.update({key: value for key, value in os.environ.items() if value})
    return values


def _build_client(config: dict[str, str], env_file: Path) -> Any:
    project_endpoint = config.get("FOUNDRY_PROJECT_ENDPOINT") or config.get(
        "AZURE_AI_PROJECT_ENDPOINT"
    )
    foundry_model = config.get("FOUNDRY_MODEL") or config.get(
        "AZURE_AI_MODEL_DEPLOYMENT_NAME"
    )

    if project_endpoint and foundry_model:
        from agent_framework.foundry import FoundryChatClient
        from azure.identity import DefaultAzureCredential

        return FoundryChatClient(
            project_endpoint=project_endpoint,
            model=foundry_model,
            credential=DefaultAzureCredential(),
        )

    from agent_framework.openai import OpenAIChatClient

    return OpenAIChatClient(
        env_file_path=str(env_file) if env_file.exists() else None
    )


def _safe_json(value: Any) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    try:
        return json.dumps(value, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


def _content_identity(content: Content) -> tuple[Any, ...]:
    return (
        getattr(content, "type", None),
        getattr(content, "id", None),
        getattr(content, "call_id", None),
        getattr(content, "name", None),
        str(getattr(content, "arguments", None)),
    )


async def _usage_from_stream(stream: Any) -> TokenUsage | None:
    get_final = getattr(stream, "get_final_response", None)
    if not callable(get_final):
        return None

    try:
        response = get_final()
        if inspect.isawaitable(response):
            response = await response
    except (AttributeError, RuntimeError, TypeError):
        return None

    usage = getattr(response, "usage_details", None)
    if not isinstance(usage, dict):
        return None

    input_tokens = int(usage.get("input_token_count", 0) or 0)
    output_tokens = int(usage.get("output_token_count", 0) or 0)
    if not input_tokens and not output_tokens:
        return None
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


class AgentHarness:
    """Session-scoped facade for the Microsoft Agent Framework harness."""

    def __init__(
        self,
        *,
        app_dir: str | Path | None = None,
        agent_instructions: str = DEFAULT_AGENT_INSTRUCTIONS,
    ) -> None:
        self.app_dir = Path(app_dir or Path.cwd()).resolve()
        self.env_file = self.app_dir / ".env"
        self.config = _load_configuration(self.env_file)

        client = _build_client(self.config, self.env_file)
        self.agent = create_harness_agent(
            client=client,
            name="streamlit-harness-agent",
            agent_instructions=agent_instructions,
            disable_file_access=False,
            disable_tool_auto_approval=False,
            loop_max_iterations=5,
        )
        self.session = self.agent.create_session()

    @property
    def provider_name(self) -> str:
        if self.config.get("FOUNDRY_PROJECT_ENDPOINT") or self.config.get(
            "AZURE_AI_PROJECT_ENDPOINT"
        ):
            return "Microsoft Foundry"
        return "OpenAI / Azure OpenAI"

    @property
    def model_name(self) -> str | None:
        return (
            self.config.get("FOUNDRY_MODEL")
            or self.config.get("AZURE_AI_MODEL_DEPLOYMENT_NAME")
            or self.config.get("OPENAI_CHAT_MODEL")
            or self.config.get("OPENAI_MODEL")
            or self.config.get("AZURE_OPENAI_CHAT_MODEL")
            or self.config.get("AZURE_OPENAI_MODEL")
        )

    def reset_session(self) -> None:
        """Start a new independent Agent Framework conversation."""
        self.session = self.agent.create_session()

    def stream(
        self,
        agent_input: str | list[Message],
    ) -> Generator[HarnessStreamItem, None, None]:
        """Synchronously yield a context-safe stream of harness updates."""
        updates, future = _get_runtime().submit(
            self.agent,
            self.session,
            agent_input,
        )
        seen: set[tuple[Any, ...]] = set()
        stream_error: Exception | None = None

        while True:
            kind, payload = updates.get()

            if kind == "update":
                update = payload
                for content in getattr(update, "contents", ()) or ():
                    identity = _content_identity(content)
                    if identity in seen:
                        continue
                    seen.add(identity)

                    if getattr(content, "type", None) == "function_approval_request":
                        yield HarnessStreamItem("approval", content)

                    activity = self.activity_from_content(content)
                    if activity is not None:
                        yield HarnessStreamItem("activity", activity)

                if update.text:
                    yield HarnessStreamItem("text", update.text)

            elif kind == "usage":
                yield HarnessStreamItem("usage", payload)
            elif kind == "error":
                stream_error = payload
            elif kind == "done":
                break

        try:
            future.result()
        except Exception as exc:
            if stream_error is None:
                stream_error = exc

        if stream_error is not None:
            raise RuntimeError(
                f"{type(stream_error).__name__}: {stream_error}"
            ) from stream_error

    @staticmethod
    def tool_name(content: Content) -> str:
        function_call = getattr(content, "function_call", None)
        return str(
            getattr(function_call, "name", None)
            or getattr(content, "name", None)
            or getattr(content, "tool_name", None)
            or "tool"
        )

    @staticmethod
    def approval_arguments(request: Content) -> str:
        function_call = getattr(request, "function_call", None)
        arguments = getattr(function_call, "arguments", None)
        return _safe_json(arguments) if arguments else ""

    @classmethod
    def activity_from_content(
        cls,
        content: Content,
    ) -> HarnessActivity | None:
        content_type = str(getattr(content, "type", ""))

        if content_type == "function_call":
            return HarnessActivity(
                label=f"Called {cls.tool_name(content)}",
                body=_safe_json(getattr(content, "arguments", None)),
            )
        if content_type == "function_result":
            return HarnessActivity(
                label=f"Result from {cls.tool_name(content)}",
                body=_safe_json(getattr(content, "result", None)),
            )
        if content_type in {"search_tool_call", "web_search_call"}:
            return HarnessActivity(label="Searched the web")
        if content_type in {"search_tool_result", "web_search_result"}:
            return HarnessActivity(
                label="Web search result",
                body=_safe_json(getattr(content, "result", None)),
            )
        if content_type == "error":
            return HarnessActivity(
                label="Agent error",
                body=str(getattr(content, "message", None) or "Unknown error"),
            )
        if content_type == "function_approval_request":
            return HarnessActivity(
                label=f"Approval requested for {cls.tool_name(content)}"
            )
        return None

    @staticmethod
    def _approval_response(request: Content, decision: str) -> Content:
        if decision == "Deny":
            return request.to_function_approval_response(approved=False)
        if decision == "Always approve this tool":
            return create_always_approve_tool_response(
                request,
                reason="Approved in the Streamlit harness",
            )
        if decision == "Always approve this tool with these arguments":
            return create_always_approve_tool_with_arguments_response(
                request,
                reason="Approved in the Streamlit harness",
            )
        return request.to_function_approval_response(approved=True)

    def build_approval_message(
        self,
        requests: Sequence[Content],
        decisions: Sequence[str],
    ) -> Message:
        """Create the framework message used to resume pending tool calls."""
        if len(requests) != len(decisions):
            raise ValueError("Each approval request must have one decision.")
        return Message(
            role="user",
            contents=[
                self._approval_response(request, decision)
                for request, decision in zip(requests, decisions, strict=True)
            ],
        )

