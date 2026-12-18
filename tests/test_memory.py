"""Unit tests for SQLite persistent MemoryStore."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexus_agent.memory import MemoryStore


class TestMemoryStore(unittest.TestCase):
    def test_persists_runs_steps_and_ranked_memories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "mem.db"
            store = MemoryStore(db)
            store.save_memory("python testing", "Use unittest discover -s tests -v", tags=["ci", "python"], importance=4)
            store.save_memory("docker setup", "Expose port 8787 in Dockerfile", tags=["docker"], importance=2)

            hits = store.search_memories("python ci testing", limit=5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["topic"], "python testing")

            run_id = store.create_run("Verify test suite", "offline")
            store.add_step(run_id, step_index=1, phase="execute", title="Run check", observation="ok", passed=True)
            store.finish_run(run_id, "completed", "All checks passed")

            runs = store.list_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "completed")
            self.assertEqual(len(runs[0]["steps"]), 1)


if __name__ == "__main__":
    unittest.main()
