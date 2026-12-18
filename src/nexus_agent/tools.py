"""Sandboxed workspace, safe Python execution, and persistent memory tools."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from .memory import MemoryStore


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and callable handler for an agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


class SandboxToolbox:
    """Provides path-confined workspace tools, Python runner, and memory tools."""

    def __init__(self, workspace_root: str | Path, memory: MemoryStore, *, python_timeout_s: float = 5.0) -> None:
        self.root = Path(workspace_root).resolve()
        self.memory = memory
        self.python_timeout_s = python_timeout_s
        self._tools: dict[str, ToolDefinition] = self._build_tools()

    def _resolve_safe(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise PermissionError(f"Path '{rel_path}' escapes sandbox root '{self.root}'.")
        return candidate

    def definitions(self) -> list[ToolDefinition]:
        """Return all available tool definitions."""
        return list(self._tools.values())

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        """Execute a named tool safely, returning (success, output_text)."""
        tool = self._tools.get(name)
        if tool is None:
            return False, f"Unknown tool: {name}"
        try:
            return True, tool.handler(args)
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _build_tools(self) -> dict[str, ToolDefinition]:
        tools = [
            ToolDefinition(
                name="list_files",
                description="List files inside the sandboxed workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "default": "."}},
                },
                handler=self._list_files,
            ),
            ToolDefinition(
                name="read_file",
                description="Read a UTF-8 file inside the sandboxed workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                handler=self._read_file,
            ),
            ToolDefinition(
                name="write_file",
                description="Write text content to a relative file path inside the sandboxed workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
                handler=self._write_file,
            ),
            ToolDefinition(
                name="run_python",
                description="Execute a short Python snippet in a bounded subprocess inside the workspace.",
                parameters={
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
                handler=self._run_python,
            ),
            ToolDefinition(
                name="recall_memory",
                description="Search persistent long-term SQLite memory for relevant past facts.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}},
                    "required": ["query"],
                },
                handler=self._recall_memory,
            ),
            ToolDefinition(
                name="save_memory",
                description="Save a verified fact or lesson to persistent SQLite memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "content": {"type": "string"},
                        "importance": {"type": "integer", "default": 2},
                    },
                    "required": ["topic", "content"],
                },
                handler=self._save_memory,
            ),
        ]
        return {t.name: t for t in tools}

    def _list_files(self, args: dict[str, Any]) -> str:
        target = self._resolve_safe(str(args.get("path", ".")))
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {target}")
        items = [
            p.relative_to(self.root).as_posix()
            for p in sorted(target.rglob("*"))
            if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
        ][:100]
        return json.dumps(items, ensure_ascii=False)

    def _read_file(self, args: dict[str, Any]) -> str:
        target = self._resolve_safe(str(args["path"]))
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {args['path']}")
        return target.read_text(encoding="utf-8", errors="replace")[:8000]

    def _write_file(self, args: dict[str, Any]) -> str:
        target = self._resolve_safe(str(args["path"]))
        target.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {target.relative_to(self.root).as_posix()}"

    def _run_python(self, args: dict[str, Any]) -> str:
        code = str(args["code"])
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.python_timeout_s,
            check=False,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            raise RuntimeError(f"Exit code {proc.returncode}: {output}")
        return output or "(executed with no stdout)"

    def _recall_memory(self, args: dict[str, Any]) -> str:
        hits = self.memory.search_memories(str(args["query"]), limit=int(args.get("limit", 5)))
        return json.dumps(hits, ensure_ascii=False)

    def _save_memory(self, args: dict[str, Any]) -> str:
        mem_id = self.memory.save_memory(
            topic=str(args["topic"]),
            content=str(args["content"]),
            importance=int(args.get("importance", 2)),
        )
        return f"Saved memory {mem_id}"
