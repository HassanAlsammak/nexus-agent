"""Sandboxed workspace, code search, dev command runner, web search/fetch, and memory tools."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import ipaddress
import json
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
from typing import Any, Callable
import urllib.parse
import urllib.request

from .memory import MemoryStore

ALLOWED_DEV_BINARIES = frozenset({"python", "python3", "py", "node", "npm", "git", "pytest"})
BLOCKED_GIT_SUBCOMMANDS = frozenset({"push", "remote", "credential", "config"})


class _TextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor skipping script and style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = " ".join(data.split())
            if stripped:
                self._chunks.append(stripped)

    def text(self) -> str:
        return "\n".join(self._chunks)


def parse_duckduckgo_html(html_text: str, limit: int = 5) -> list[dict[str, str]]:
    """Extract search result titles, URLs, and snippets from DuckDuckGo HTML markup."""
    results: list[dict[str, str]] = []
    link_re = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snip_re = re.compile(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
        re.IGNORECASE | re.DOTALL,
    )
    links = link_re.findall(html_text)
    snippets = snip_re.findall(html_text)

    for idx, (raw_href, raw_title) in enumerate(links[: max(1, limit)]):
        href = raw_href
        if "uddg=" in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            if qs.get("uddg"):
                href = qs["uddg"][0]
        title = re.sub(r"<[^>]+>", "", raw_title).strip()
        snippet_raw = ""
        if idx < len(snippets):
            snippet_raw = snippets[idx][0] or snippets[idx][1]
        snippet = re.sub(r"<[^>]+>", "", snippet_raw).strip()
        if title and href:
            results.append({"title": title, "url": href, "snippet": snippet})
    return results


def validate_public_http_url(url: str) -> str:
    """Validate that url is HTTP(S) and does not resolve to loopback/private/link-local IPs."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{parsed.scheme}'; only http/https allowed.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a valid hostname.")
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise PermissionError(f"Blocked local/private host: {host}")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{host}': {exc}") from exc

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise PermissionError(f"Blocked non-public IP address '{ip_str}' for host '{host}'.")

    return url.strip()


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and callable handler for an agent tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


class SandboxToolbox:
    """Provides path-confined workspace tools, dev/test runners, web search/fetch, and memory tools."""

    def __init__(
        self,
        workspace_root: str | Path,
        memory: MemoryStore,
        *,
        python_timeout_s: float = 15.0,
    ) -> None:
        self.root = Path(workspace_root).resolve()
        self.memory = memory
        self.python_timeout_s = python_timeout_s
        self._tools: dict[str, ToolDefinition] = self._build_tools()

    def _resolve_safe(self, rel_path: str) -> Path:
        candidate = (self.root / rel_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise PermissionError(f"Path '{rel_path}' escapes sandbox root '{self.root}'.")
        if candidate.name == ".env" or candidate.name.startswith(".env."):
            raise PermissionError(f"Access to sensitive environment file '{candidate.name}' is blocked.")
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
                name="search_code",
                description="Search for a substring across files inside the sandboxed workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string", "default": "."},
                        "max_matches": {"type": "integer", "default": 30},
                    },
                    "required": ["query"],
                },
                handler=self._search_code,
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
                name="run_tests",
                description="Run unittest discovery inside the sandboxed workspace and return pass/fail output.",
                parameters={
                    "type": "object",
                    "properties": {
                        "start_dir": {"type": "string", "default": "tests"},
                        "pattern": {"type": "string", "default": "test*.py"},
                    },
                },
                handler=self._run_tests,
            ),
            ToolDefinition(
                name="run_dev_command",
                description=(
                    "Run an allowlisted developer CLI command (python, node, npm, git, pytest) "
                    "safely inside the workspace without shell=True."
                ),
                parameters={
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
                handler=self._run_dev_command,
            ),
            ToolDefinition(
                name="git_inspect",
                description="Inspect repository status, recent commits, or diff in read-only mode.",
                parameters={
                    "type": "object",
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["status", "diff", "log"],
                            "default": "status",
                        }
                    },
                },
                handler=self._git_inspect,
            ),
            ToolDefinition(
                name="web_search",
                description="Search the public web for documentation, APIs, or current information.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
                handler=self._web_search,
            ),
            ToolDefinition(
                name="fetch_url",
                description="Fetch readable text from a public HTTP/HTTPS URL (SSRF-protected).",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "max_chars": {"type": "integer", "default": 4000},
                    },
                    "required": ["url"],
                },
                handler=self._fetch_url,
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
            if p.is_file()
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
            and p.name != ".env"
            and not p.name.startswith(".env.")
        ][:150]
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

    def _search_code(self, args: dict[str, Any]) -> str:
        query = str(args["query"])
        if not query:
            raise ValueError("Search query must not be empty.")
        target = self._resolve_safe(str(args.get("path", ".")))
        max_matches = max(1, int(args.get("max_matches", 30)))
        matches: list[dict[str, Any]] = []
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        for fp in files:
            if ".git" in fp.parts or "__pycache__" in fp.parts or fp.name == ".env" or fp.name.startswith(".env."):
                continue
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for line_no, line in enumerate(text.splitlines(), start=1):
                if query in line:
                    matches.append(
                        {
                            "file": fp.relative_to(self.root).as_posix(),
                            "line": line_no,
                            "text": line.strip()[:180],
                        }
                    )
                    if len(matches) >= max_matches:
                        return json.dumps(matches, ensure_ascii=False)
        return json.dumps(matches, ensure_ascii=False)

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

    def _run_tests(self, args: dict[str, Any]) -> str:
        start_dir = str(args.get("start_dir", "tests"))
        self._resolve_safe(start_dir)
        pattern = str(args.get("pattern", "test*.py"))
        env_cmd = [sys.executable, "-m", "unittest", "discover", "-s", start_dir, "-p", pattern, "-v"]
        proc = subprocess.run(
            env_cmd,
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(self.python_timeout_s, 15.0),
            check=False,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()[:6000]
        if proc.returncode != 0:
            raise RuntimeError(f"Tests failed (exit {proc.returncode}):\n{output}")
        return output or "Tests passed."

    def _run_dev_command(self, args: dict[str, Any]) -> str:
        raw = str(args["command"]).strip()
        if not raw:
            raise ValueError("Command must not be empty.")
        tokens = shlex.split(raw)
        binary = Path(tokens[0]).stem.lower()
        if binary not in ALLOWED_DEV_BINARIES:
            raise PermissionError(
                f"Binary '{tokens[0]}' is not allowed. Allowed: {sorted(ALLOWED_DEV_BINARIES)}"
            )
        if binary == "git" and len(tokens) > 1 and tokens[1].lower() in BLOCKED_GIT_SUBCOMMANDS:
            raise PermissionError(f"Git subcommand '{tokens[1]}' is blocked by sandbox policy.")

        if binary in ("python", "python3", "py"):
            tokens[0] = sys.executable

        proc = subprocess.run(
            tokens,
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20.0,
            check=False,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()[:6000]
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed (exit {proc.returncode}):\n{output}")
        return output or "(command succeeded with no output)"

    def _git_inspect(self, args: dict[str, Any]) -> str:
        mode = str(args.get("mode", "status"))
        cmd_map = {
            "status": ["git", "status", "--short"],
            "diff": ["git", "diff"],
            "log": ["git", "log", "-n", "5", "--oneline"],
        }
        if mode not in cmd_map:
            raise ValueError(f"Unsupported git_inspect mode '{mode}'; choose status, diff, or log.")
        proc = subprocess.run(
            cmd_map[mode],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            raise RuntimeError(f"git {mode} failed: {output}")
        return output[:6000] or f"(git {mode}: clean / empty)"

    def _web_search(self, args: dict[str, Any]) -> str:
        query = str(args["query"]).strip()
        if not query:
            raise ValueError("Search query must not be empty.")
        limit = max(1, min(10, int(args.get("limit", 5))))
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "nexus-agent/0.1 (+https://github.com/HassanAlsammak/nexus-agent)"},
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            html_body = resp.read(250_000).decode("utf-8", errors="replace")
        hits = parse_duckduckgo_html(html_body, limit=limit)
        return json.dumps(hits, ensure_ascii=False, indent=2)

    def _fetch_url(self, args: dict[str, Any]) -> str:
        url = validate_public_http_url(str(args["url"]))
        max_chars = max(200, min(20_000, int(args.get("max_chars", 4000))))
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "nexus-agent/0.1 (+https://github.com/HassanAlsammak/nexus-agent)"},
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            raw_bytes = resp.read(200_000)
            content_type = resp.headers.get("Content-Type", "")
        text = raw_bytes.decode("utf-8", errors="replace")
        if "html" in content_type.lower() or "<html" in text[:400].lower():
            extractor = _TextExtractor()
            extractor.feed(text)
            text = extractor.text()
        return text[:max_chars]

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
