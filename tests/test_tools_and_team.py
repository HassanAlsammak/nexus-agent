"""Tests for search_code, run_tests, git_inspect, SSRF-safe fetch_url, and TeamCoordinator."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexus_agent.llm import AgentAction, BaseLLM
from nexus_agent.memory import MemoryStore
from nexus_agent.team import TeamCoordinator
from nexus_agent.tools import SandboxToolbox, ToolDefinition, validate_public_http_url


class ScriptedRoleLLM(BaseLLM):
    """Minimal scripted LLM to verify TeamCoordinator revision cycle."""

    provider_name = "scripted-role"

    def __init__(self, responses: list[AgentAction]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def step(self, messages: list[dict], tools: list[ToolDefinition], system_prompt: str) -> AgentAction:
        action = self._responses[self._idx]
        self._idx += 1
        return action


class TestToolsAndTeam(unittest.TestCase):
    def test_ssrf_url_validation_blocks_localhost_and_private_ips(self) -> None:
        with self.assertRaises(ValueError):
            validate_public_http_url("file:///etc/passwd")
        with self.assertRaises(PermissionError):
            validate_public_http_url("http://localhost:8080/admin")
        with self.assertRaises(PermissionError):
            validate_public_http_url("http://127.0.0.1/secret")
        with self.assertRaises(PermissionError):
            validate_public_http_url("http://192.168.1.10/status")

    def test_search_code_run_tests_and_git_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_calc.py").write_text(
                "import unittest\n"
                "from calc import add\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-b", "main"], cwd=str(root), capture_output=True, check=True)

            mem = MemoryStore(root / "m.db")
            toolbox = SandboxToolbox(root, mem)

            ok_search, out_search = toolbox.execute("search_code", {"query": "def add"})
            self.assertTrue(ok_search)
            hits = json.loads(out_search)
            self.assertEqual(hits[0]["file"], "calc.py")

            ok_tests, out_tests = toolbox.execute("run_tests", {"start_dir": "tests"})
            self.assertTrue(ok_tests)
            self.assertIn("OK", out_tests)

            ok_git, out_git = toolbox.execute("git_inspect", {"mode": "status"})
            self.assertTrue(ok_git)
            self.assertIn("calc.py", out_git)

            ok_fetch, out_fetch = toolbox.execute("fetch_url", {"url": "http://127.0.0.1:9999"})
            self.assertFalse(ok_fetch)
            self.assertIn("PermissionError", out_fetch)

            (root / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
            ok_read_env, out_read_env = toolbox.execute("read_file", {"path": ".env"})
            self.assertFalse(ok_read_env)
            self.assertIn("PermissionError", out_read_env)
            ok_list, out_list = toolbox.execute("list_files", {})
            self.assertTrue(ok_list)
            self.assertNotIn(".env", json.loads(out_list))

    def test_team_coordinator_offline_and_revision_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            db = root / "team.db"

            # Offline end-to-end team run
            team = TeamCoordinator(workspace_root=root, memory_db=db, provider_name="offline")
            res = team.run_goal("Audit workspace structure")
            self.assertEqual(res.status, "completed")
            self.assertTrue(res.reviewer_verdict.startswith("APPROVED"))

            # Scripted revision loop: Reviewer rejects first pass, approves second pass
            planner = ScriptedRoleLLM([AgentAction(content="1. Write hello.txt")])
            coder = ScriptedRoleLLM(
                [
                    AgentAction(content="Drafted hello.txt"),
                    AgentAction(content="Fixed hello.txt as requested"),
                ]
            )
            reviewer = ScriptedRoleLLM(
                [
                    AgentAction(content="REVISION_NEEDED: include verification summary."),
                    AgentAction(content="APPROVED: verification summary included."),
                ]
            )
            rev_team = TeamCoordinator(
                workspace_root=root,
                memory_db=db,
                planner_llm=planner,
                coder_llm=coder,
                reviewer_llm=reviewer,
                max_revisions=1,
            )
            rev_res = rev_team.run_goal("Create hello.txt")
            self.assertEqual(rev_res.status, "completed")
            self.assertEqual(rev_res.revisions, 1)


if __name__ == "__main__":
    unittest.main()
