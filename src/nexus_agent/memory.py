"""SQLite-backed persistent episodic and semantic memory store for nexus-agent."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator
import uuid


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9_]{2,}", text.lower()))


class MemoryStore:
    """Persists agent runs, execution steps, and searchable long-term facts in SQLite."""

    def __init__(self, db_path: str | Path = "nexus_memory.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_answer TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    phase TEXT NOT NULL,
                    title TEXT NOT NULL,
                    tool_name TEXT,
                    tool_args TEXT,
                    observation TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    importance INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_run(self, goal: str, provider: str) -> str:
        """Create a new goal run record and return its run_id."""
        run_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, goal, provider, status, final_answer, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, goal, provider, "running", "", _utc_now()),
            )
        return run_id

    def finish_run(self, run_id: str, status: str, final_answer: str) -> None:
        """Update run status and final answer on completion."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, final_answer = ? WHERE run_id = ?",
                (status, final_answer, run_id),
            )

    def add_step(
        self,
        run_id: str,
        *,
        step_index: int,
        phase: str,
        title: str,
        observation: str,
        passed: bool = True,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
    ) -> None:
        """Persist one plan/execute/verify step."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO steps (
                    run_id, step_index, phase, title, tool_name, tool_args, observation, passed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_index,
                    phase,
                    title,
                    tool_name,
                    json.dumps(tool_args or {}, ensure_ascii=False),
                    observation,
                    1 if passed else 0,
                    _utc_now(),
                ),
            )

    def save_memory(
        self,
        topic: str,
        content: str,
        *,
        tags: list[str] | tuple[str, ...] = (),
        importance: int = 2,
    ) -> str:
        """Store a reusable long-term fact or lesson learned."""
        memory_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO memories (memory_id, topic, content, tags, importance, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    memory_id,
                    topic,
                    content,
                    json.dumps(list(tags), ensure_ascii=False),
                    max(1, min(5, int(importance))),
                    _utc_now(),
                ),
            )
        return memory_id

    def search_memories(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Retrieve relevant long-term memories ranked by token overlap and importance."""
        query_tokens = _tokenize(query)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT memory_id, topic, content, tags, importance, created_at FROM memories"
            ).fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            item = {
                "memory_id": row["memory_id"],
                "topic": row["topic"],
                "content": row["content"],
                "tags": json.loads(row["tags"]),
                "importance": row["importance"],
                "created_at": row["created_at"],
            }
            haystack = _tokenize(f"{row['topic']} {row['content']} {row['tags']}")
            overlap = len(query_tokens & haystack) if query_tokens else 1
            if query_tokens and overlap == 0:
                continue
            score = overlap * 2.0 + float(row["importance"]) * 0.5
            scored.append((score, item))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["created_at"]), reverse=False)
        return [item for _, item in scored[: max(1, limit)]]

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent goal runs along with their recorded steps."""
        with self._connect() as conn:
            run_rows = conn.execute(
                "SELECT run_id, goal, provider, status, final_answer, created_at FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for r in run_rows:
                step_rows = conn.execute(
                    """
                    SELECT step_index, phase, title, tool_name, tool_args, observation, passed, created_at
                    FROM steps WHERE run_id = ? ORDER BY id ASC
                    """,
                    (r["run_id"],),
                ).fetchall()
                results.append(
                    {
                        "run_id": r["run_id"],
                        "goal": r["goal"],
                        "provider": r["provider"],
                        "status": r["status"],
                        "final_answer": r["final_answer"],
                        "created_at": r["created_at"],
                        "steps": [
                            {
                                "step_index": s["step_index"],
                                "phase": s["phase"],
                                "title": s["title"],
                                "tool_name": s["tool_name"],
                                "tool_args": json.loads(s["tool_args"] or "{}"),
                                "observation": s["observation"],
                                "passed": bool(s["passed"]),
                                "created_at": s["created_at"],
                            }
                            for s in step_rows
                        ],
                    }
                )
        return results
