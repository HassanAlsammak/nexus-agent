"""HTTP REST API and Web Studio server for nexus-agent."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any

from .engine import NexusAgent
from .llm import select_provider
from .team import TeamCoordinator

STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_local_env(workspace_root: Path) -> None:
    """Load non-empty KEY=VALUE entries from workspace .env into os.environ if unset."""
    env_file = workspace_root / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip().strip('"').strip("'")
        if clean_key in ("GEMINI_API_KEY", "OPENAI_API_KEY") and clean_val and not os.environ.get(clean_key):
            os.environ[clean_key] = clean_val


def save_local_env_key(workspace_root: Path, key_name: str, key_value: str) -> None:
    """Persist GEMINI_API_KEY or OPENAI_API_KEY to local workspace .env (gitignored)."""
    if key_name not in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        raise ValueError(f"Unsupported config key: {key_name}")
    clean_val = key_value.strip()
    if not clean_val:
        raise ValueError("API key value must not be empty.")
    os.environ[key_name] = clean_val

    env_file = workspace_root / ".env"
    existing_lines: list[str] = []
    if env_file.is_file():
        existing_lines = [
            ln
            for ln in env_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if not ln.strip().startswith(f"{key_name}=")
        ]
    existing_lines.append(f"{key_name}={clean_val}")
    env_file.write_text("\n".join(existing_lines) + "\n", encoding="utf-8")


class StudioHandler(BaseHTTPRequestHandler):
    """Serves the NexusAgent Web Studio UI and JSON endpoints."""

    workspace_root: Path = Path(".").resolve()
    memory_db: Path = Path("nexus_memory.db").resolve()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, content: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            raise ValueError("Request body must be between 1 byte and 1 MB.")
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _make_agent(self, provider_name: str = "auto", api_key: str | None = None) -> NexusAgent:
        return NexusAgent(
            workspace_root=self.workspace_root,
            memory_db=self.memory_db,
            provider=select_provider(provider_name, api_key=api_key),
        )

    def do_GET(self) -> None:  # noqa: N802
        load_local_env(self.workspace_root)
        if self.path in ("/", "/index.html"):
            self._send_html(HTTPStatus.OK, (STATIC_DIR / "index.html").read_bytes())
            return
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "nexus-agent"})
            return
        if self.path == "/api/state":
            agent = self._make_agent("offline")
            self._send_json(
                HTTPStatus.OK,
                {
                    "config": {
                        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
                        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
                    },
                    "runs": agent.memory.list_runs(limit=20),
                    "memories": agent.memory.search_memories("", limit=30),
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        load_local_env(self.workspace_root)
        try:
            body = self._read_json()
            if self.path == "/api/config":
                gemini_key = str(body.get("gemini_api_key", "")).strip()
                openai_key = str(body.get("openai_api_key", "")).strip()
                if not gemini_key and not openai_key:
                    raise ValueError("Provide 'gemini_api_key' or 'openai_api_key'.")
                if gemini_key:
                    save_local_env_key(self.workspace_root, "GEMINI_API_KEY", gemini_key)
                if openai_key:
                    save_local_env_key(self.workspace_root, "OPENAI_API_KEY", openai_key)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
                        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
                    },
                )
                return

            if self.path == "/api/run":
                goal = str(body.get("goal", "")).strip()
                if not goal:
                    raise ValueError("Field 'goal' is required.")
                provider_name = str(body.get("provider", "auto"))
                api_key = str(body.get("api_key", "")).strip() or None
                agent = self._make_agent(provider_name, api_key=api_key)
                res = agent.run_goal(goal)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "run_id": res.run_id,
                        "goal": res.goal,
                        "provider": res.provider,
                        "status": res.status,
                        "final_answer": res.final_answer,
                        "steps_executed": res.steps_executed,
                    },
                )
                return

            if self.path == "/api/team-run":
                goal = str(body.get("goal", "")).strip()
                if not goal:
                    raise ValueError("Field 'goal' is required.")
                provider_name = str(body.get("provider", "auto"))
                api_key = str(body.get("api_key", "")).strip() or None
                team = TeamCoordinator(
                    workspace_root=self.workspace_root,
                    memory_db=self.memory_db,
                    provider_name=provider_name,
                    api_key=api_key,
                )
                res = team.run_goal(goal)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "run_id": res.run_id,
                        "goal": res.goal,
                        "provider": res.provider,
                        "status": res.status,
                        "revisions": res.revisions,
                        "reviewer_verdict": res.reviewer_verdict,
                        "final_answer": res.final_answer,
                    },
                )
                return

            if self.path == "/api/memory":
                topic = str(body.get("topic", "")).strip()
                content = str(body.get("content", "")).strip()
                if not topic or not content:
                    raise ValueError("Fields 'topic' and 'content' are required.")
                agent = self._make_agent("offline")
                mem_id = agent.memory.save_memory(topic, content, importance=int(body.get("importance", 3)))
                self._send_json(HTTPStatus.OK, {"memory_id": mem_id})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except json.JSONDecodeError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})


def create_studio_server(
    workspace_root: str | Path = ".",
    memory_db: str | Path = "nexus_memory.db",
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    resolved_root = Path(workspace_root).resolve()
    load_local_env(resolved_root)

    class ConfiguredHandler(StudioHandler):
        pass

    ConfiguredHandler.workspace_root = resolved_root
    ConfiguredHandler.memory_db = Path(memory_db).resolve()
    return ThreadingHTTPServer((host, port), ConfiguredHandler)
