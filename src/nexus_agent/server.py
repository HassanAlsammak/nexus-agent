"""HTTP REST API and Web Studio server for nexus-agent."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from .engine import NexusAgent
from .llm import select_provider
from .team import TeamCoordinator

STATIC_DIR = Path(__file__).resolve().parent / "static"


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

    def _make_agent(self, provider_name: str = "auto") -> NexusAgent:
        return NexusAgent(
            workspace_root=self.workspace_root,
            memory_db=self.memory_db,
            provider=select_provider(provider_name),
        )

    def do_GET(self) -> None:  # noqa: N802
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
                    "runs": agent.memory.list_runs(limit=20),
                    "memories": agent.memory.search_memories("", limit=30),
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
            if self.path == "/api/run":
                goal = str(body.get("goal", "")).strip()
                if not goal:
                    raise ValueError("Field 'goal' is required.")
                provider_name = str(body.get("provider", "auto"))
                agent = self._make_agent(provider_name)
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
                team = TeamCoordinator(
                    workspace_root=self.workspace_root,
                    memory_db=self.memory_db,
                    provider_name=provider_name,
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

    class ConfiguredHandler(StudioHandler):
        pass

    ConfiguredHandler.workspace_root = Path(workspace_root).resolve()
    ConfiguredHandler.memory_db = Path(memory_db).resolve()
    return ThreadingHTTPServer((host, port), ConfiguredHandler)
