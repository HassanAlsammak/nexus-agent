"""HTTP REST API and Web Studio server for nexus-agent."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any
import urllib.parse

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
    workspaces_base: Path = Path(".").resolve().parent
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

    def _send_bytes(self, status: int, content_type: str, content: bytes, *, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        if filename:
            safe_name = Path(filename).name.replace('"', "")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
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

    def _resolve_workspace(self, requested: str | None, *, create: bool = False) -> Path:
        if not requested or not requested.strip():
            return self.workspace_root
        raw = requested.strip()
        candidate = Path(raw)
        resolved = candidate.resolve() if candidate.is_absolute() else (self.workspaces_base / candidate).resolve()
        if not resolved.is_relative_to(self.workspaces_base):
            raise ValueError(f"Workspace '{raw}' must stay inside '{self.workspaces_base}'.")
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def _list_workspace_files(self, ws_root: Path) -> list[str]:
        if not ws_root.is_dir():
            return []
        return [
            p.relative_to(ws_root).as_posix()
            for p in sorted(ws_root.rglob("*"))
            if p.is_file()
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
            and p.name != ".env"
            and not p.name.startswith(".env.")
            and not p.name.endswith(".db")
        ][:120]

    def _make_agent(
        self,
        provider_name: str = "auto",
        api_key: str | None = None,
        workspace: Path | None = None,
    ) -> NexusAgent:
        return NexusAgent(
            workspace_root=workspace or self.workspace_root,
            memory_db=self.memory_db,
            provider=select_provider(provider_name, api_key=api_key),
        )

    def do_GET(self) -> None:  # noqa: N802
        load_local_env(self.workspace_root)
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)

        if parsed.path in ("/", "/index.html"):
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", (STATIC_DIR / "index.html").read_bytes())
            return
        if parsed.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "nexus-agent"})
            return
        if parsed.path == "/api/files":
            try:
                ws_name = (query.get("workspace") or [None])[0]
                ws_root = self._resolve_workspace(ws_name, create=False)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "workspace": str(ws_root),
                        "files": self._list_workspace_files(ws_root),
                    },
                )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if parsed.path in ("/api/download", "/api/preview"):
            try:
                ws_name = (query.get("workspace") or [None])[0]
                rel_path = (query.get("path") or [""])[0]
                if not rel_path:
                    raise ValueError("Missing 'path' query parameter.")
                ws_root = self._resolve_workspace(ws_name, create=False)
                target = (ws_root / rel_path).resolve()
                if not target.is_relative_to(ws_root):
                    raise ValueError("Invalid file path.")
                if target.name == ".env" or target.name.startswith(".env."):
                    raise ValueError("Access to .env files is blocked.")
                if not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
                    return
                if parsed.path == "/api/preview":
                    ext = target.suffix.lower()
                    ctype = "text/html; charset=utf-8" if ext in (".html", ".htm") else "text/plain; charset=utf-8"
                    self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())
                else:
                    self._send_bytes(
                        HTTPStatus.OK,
                        "application/octet-stream",
                        target.read_bytes(),
                        filename=target.name,
                    )
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if parsed.path == "/api/state":
            ws_name = (query.get("workspace") or [None])[0]
            try:
                ws_root = self._resolve_workspace(ws_name, create=False)
            except ValueError:
                ws_root = self.workspace_root
            agent = self._make_agent("offline", workspace=ws_root)
            self._send_json(
                HTTPStatus.OK,
                {
                    "config": {
                        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
                        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
                        "default_workspace": self.workspace_root.name,
                        "workspaces_base": str(self.workspaces_base),
                    },
                    "workspace": str(ws_root),
                    "files": self._list_workspace_files(ws_root),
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
                ws_root = self._resolve_workspace(body.get("workspace"), create=True)
                agent = self._make_agent(provider_name, api_key=api_key, workspace=ws_root)
                res = agent.run_goal(goal)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "run_id": res.run_id,
                        "goal": res.goal,
                        "provider": res.provider,
                        "status": res.status,
                        "workspace": str(ws_root),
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
                ws_root = self._resolve_workspace(body.get("workspace"), create=True)
                team = TeamCoordinator(
                    workspace_root=ws_root,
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
                        "workspace": str(ws_root),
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
    workspaces_base: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    resolved_root = Path(workspace_root).resolve()
    resolved_base = Path(workspaces_base).resolve() if workspaces_base else resolved_root.parent
    load_local_env(resolved_root)

    class ConfiguredHandler(StudioHandler):
        pass

    ConfiguredHandler.workspace_root = resolved_root
    ConfiguredHandler.workspaces_base = resolved_base
    ConfiguredHandler.memory_db = Path(memory_db).resolve()
    return ThreadingHTTPServer((host, port), ConfiguredHandler)
