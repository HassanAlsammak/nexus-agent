"""Unified LLM providers for nexus-agent (Gemini, OpenAI-compatible, Ollama, and Offline)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any
import urllib.error
import urllib.request

from .tools import ToolDefinition


@dataclass(frozen=True)
class AgentAction:
    """Normalized LLM decision: either invoke a tool or produce final text."""

    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    thought_signature: str | None = None


class BaseLLM(ABC):
    """Abstract model interface used by NexusAgent."""

    provider_name: str = "base"

    @abstractmethod
    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        """Generate the next tool call or final answer."""


def _extract_retry_delay_s(error_body: str, attempt: int) -> float:
    """Parse API-suggested retry delay or fall back to bounded exponential backoff."""
    match = re.search(r"retry(?:Delay| in)\D+([0-9]+(?:\.[0-9]+)?)\s*s", error_body, re.IGNORECASE)
    if match:
        return min(30.0, max(1.0, float(match.group(1)) + 0.5))
    return min(20.0, 3.0 * (2**attempt))


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 60.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Send a JSON POST request with automatic retry on HTTP 429 / 503 transient errors."""
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 503) and attempt < max_retries:
                time.sleep(_extract_retry_delay_s(detail, attempt))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    raise RuntimeError(f"Exhausted retries calling {url}")


class OfflinePlannerLLM(BaseLLM):
    """Deterministic multi-step agent engine for offline demos, benchmarks, and CI tests."""

    provider_name = "offline"

    def __init__(self, role: str = "solo") -> None:
        self.role = role

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        tool_turns = [m for m in messages if m.get("role") == "tool"]
        goal_text = str(messages[0].get("content", "")) if messages else ""

        if self.role == "planner":
            if len(tool_turns) == 0:
                return AgentAction(tool_name="recall_memory", tool_args={"query": goal_text, "limit": 3})
            if len(tool_turns) == 1:
                return AgentAction(tool_name="list_files", tool_args={"path": "."})
            return AgentAction(
                content=(
                    f"Execution Plan for '{goal_text[:80]}':\n"
                    f"1. Inspect workspace structure ({tool_turns[1].get('content', '[]')}).\n"
                    "2. Run bounded runtime/test verification checks.\n"
                    "3. Hand off to Reviewer for final audit."
                )
            )

        if self.role == "coder":
            if len(tool_turns) == 0:
                return AgentAction(tool_name="list_files", tool_args={"path": "."})
            if len(tool_turns) == 1:
                return AgentAction(
                    tool_name="run_python",
                    tool_args={"code": "import sys; print(f'coder-check python={sys.version.split()[0]}')"},
                )
            return AgentAction(
                content=(
                    f"Coder completed checks for task. Files: {tool_turns[0].get('content', '[]')}. "
                    f"Runtime: {tool_turns[1].get('content', '')}."
                )
            )

        if self.role == "reviewer":
            if len(tool_turns) == 0:
                return AgentAction(tool_name="list_files", tool_args={"path": "."})
            if len(tool_turns) == 1:
                return AgentAction(
                    tool_name="save_memory",
                    tool_args={
                        "topic": f"team-review:{goal_text[:45]}",
                        "content": f"Planner+Coder+Reviewer verified workspace: {tool_turns[0].get('content', '[]')}",
                        "importance": 3,
                    },
                )
            return AgentAction(
                content="APPROVED: Workspace checks and verification passed review criteria."
            )

        if len(tool_turns) == 0:
            return AgentAction(
                tool_name="recall_memory",
                tool_args={"query": goal_text, "limit": 3},
            )
        if len(tool_turns) == 1:
            return AgentAction(
                tool_name="list_files",
                tool_args={"path": "."},
            )
        if len(tool_turns) == 2:
            return AgentAction(
                tool_name="run_python",
                tool_args={"code": "import sys; print(f'python={sys.version.split()[0]} status=verified')"},
            )
        if len(tool_turns) == 3:
            return AgentAction(
                tool_name="save_memory",
                tool_args={
                    "topic": goal_text[:60] or "workspace-check",
                    "content": f"Verified workspace files and runtime for goal: {goal_text[:120]}",
                    "importance": 3,
                },
            )

        files_obs = tool_turns[1].get("content", "[]")
        runtime_obs = tool_turns[2].get("content", "")
        return AgentAction(
            content=(
                f"Completed autonomous Plan-Execute-Verify run for: {goal_text}\n"
                f"- Workspace files inspected: {files_obs}\n"
                f"- Verification check: {runtime_obs}\n"
                f"- Stored verified outcome in persistent SQLite memory."
            )
        )


class GeminiLLM(BaseLLM):
    """Google Gemini REST API adapter with native function calling."""

    provider_name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiLLM.")
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "user":
                contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": msg["content"]})
                if msg.get("tool_name"):
                    fc_part: dict[str, Any] = {
                        "functionCall": {"name": msg["tool_name"], "args": msg.get("tool_args") or {}}
                    }
                    if msg.get("thought_signature"):
                        fc_part["thoughtSignature"] = msg["thought_signature"]
                    parts.append(fc_part)
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.get("tool_name", "tool"),
                                    "response": {"output": msg["content"]},
                                }
                            }
                        ],
                    }
                )

        payload: dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "tools": [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters}
                        for t in tools
                    ]
                }
            ],
        }
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            payload,
            {"Content-Type": "application/json", "x-goog-api-key": self.api_key},
        )
        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        texts: list[str] = []
        for part in parts:
            if part.get("thought"):
                continue
            if "functionCall" in part:
                fc = part["functionCall"]
                return AgentAction(
                    tool_name=str(fc.get("name", "")),
                    tool_args=dict(fc.get("args") or {}),
                    thought_signature=part.get("thoughtSignature"),
                )
            if "text" in part:
                texts.append(str(part["text"]))
        return AgentAction(content="\n".join(texts).strip())


class OpenAICompatibleLLM(BaseLLM):
    """OpenAI and OpenAI-compatible Chat Completions adapter."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAICompatibleLLM.")
        formatted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for idx, msg in enumerate(messages):
            role = msg["role"]
            if role == "assistant" and msg.get("tool_name"):
                formatted.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content", ""),
                        "tool_calls": [
                            {
                                "id": f"call_{idx}",
                                "type": "function",
                                "function": {
                                    "name": msg["tool_name"],
                                    "arguments": json.dumps(msg.get("tool_args") or {}),
                                },
                            }
                        ],
                    }
                )
            elif role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", f"call_{idx - 1}"),
                        "content": msg["content"],
                    }
                )
            else:
                formatted.append({"role": role, "content": msg.get("content", "")})

        payload = {
            "model": self.model,
            "messages": formatted,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ],
        }
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        message = (data.get("choices") or [{}])[0].get("message") or {}
        calls = message.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            return AgentAction(tool_name=str(fn.get("name", "")), tool_args=args)
        return AgentAction(content=str(message.get("content") or ""))


class OllamaLLM(BaseLLM):
    """Local Ollama chat adapter."""

    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        formatted = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": str(m.get("content", ""))} for m in messages
        ]
        payload = {
            "model": self.model,
            "messages": formatted,
            "stream": False,
            "tools": [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ],
        }
        data = _post_json(
            f"{self.base_url}/api/chat",
            payload,
            {"Content-Type": "application/json"},
            timeout=120.0,
        )
        msg = data.get("message") or {}
        calls = msg.get("tool_calls") or []
        if calls:
            fn = calls[0].get("function") or {}
            return AgentAction(tool_name=str(fn.get("name", "")), tool_args=dict(fn.get("arguments") or {}))
        return AgentAction(content=str(msg.get("content") or ""))


def select_provider(name: str = "auto", *, api_key: str | None = None) -> BaseLLM:
    """Resolve an LLM provider by explicit name, optional key override, or environment."""
    choice = name.lower().strip()
    clean_key = api_key.strip() if api_key else None
    if choice == "auto":
        if clean_key:
            return GeminiLLM(api_key=clean_key)
        if os.environ.get("GEMINI_API_KEY"):
            return GeminiLLM()
        if os.environ.get("OPENAI_API_KEY"):
            return OpenAICompatibleLLM()
        return OfflinePlannerLLM()
    if choice == "gemini":
        return GeminiLLM(api_key=clean_key)
    if choice == "openai":
        return OpenAICompatibleLLM(api_key=clean_key)
    if choice == "ollama":
        return OllamaLLM()
    if choice == "offline":
        return OfflinePlannerLLM()
    raise ValueError(f"Unsupported provider: {name}")
