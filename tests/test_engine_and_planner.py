"""Unit tests for NexusAgent Plan-Execute-Reflect-Verify loop and sandbox tools."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexus_agent.engine import NexusAgent
from nexus_agent.llm import AgentAction, BaseLLM, OfflinePlannerLLM
from nexus_agent.tools import ToolDefinition


class SelfCorrectingLLM(BaseLLM):
    """Simulates a failed tool attempt followed by recovery and verified completion."""

    provider_name = "self-correcting"

    def __init__(self) -> None:
        self.turn = 0

    def step(
        self,
        messages: list[dict],
        tools: list[ToolDefinition],
        system_prompt: str,
    ) -> AgentAction:
        self.turn += 1
        if self.turn == 1:
            return AgentAction(tool_name="read_file", tool_args={"path": "../../outside.txt"})
        if self.turn == 2:
            return AgentAction(tool_name="write_file", tool_args={"path": "out/note.txt", "content": "verified"})
        return AgentAction(content="Recovered from sandbox violation and wrote out/note.txt.")


class TestEngineAndPlanner(unittest.TestCase):
    def test_offline_planner_end_to_end_and_memory_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hello.py").write_text("print('hi')\n", encoding="utf-8")
            db = root / "nexus.db"

            agent = NexusAgent(workspace_root=root, memory_db=db, provider=OfflinePlannerLLM())
            result = agent.run_goal("Inspect workspace python runtime")
            self.assertEqual(result.status, "completed")
            self.assertIn("python=", result.final_answer)

            # Second run recalls stored memory from the first run
            result2 = agent.run_goal("Inspect workspace python runtime again")
            self.assertGreaterEqual(len(result2.recalled_memories), 1)

    def test_sandbox_escape_triggers_reflect_and_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "nexus.db"
            agent = NexusAgent(workspace_root=root, memory_db=db, provider=SelfCorrectingLLM())
            result = agent.run_goal("Write verified output")
            self.assertEqual(result.status, "completed")
            self.assertEqual((root / "out" / "note.txt").read_text(encoding="utf-8"), "verified")

            runs = agent.memory.list_runs()
            phases = [s["phase"] for s in runs[0]["steps"]]
            self.assertIn("plan", phases)
            self.assertIn("reflect", phases)
            self.assertIn("verify", phases)


if __name__ == "__main__":
    unittest.main()
