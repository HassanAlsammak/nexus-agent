"""Integration tests for nexus-agent Web Studio HTTP API and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexus_agent.cli import main as cli_main
from nexus_agent.server import create_studio_server


class TestServerAndCli(unittest.TestCase):
    def test_studio_http_endpoints_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sample.txt").write_text("ok", encoding="utf-8")
            db = root / "studio.db"

            self.assertEqual(
                cli_main(["run", "Check sample workspace", "--root", str(root), "--db", str(db), "--provider", "offline"]),
                0,
            )
            self.assertEqual(
                cli_main(["team", "Team audit sample", "--root", str(root), "--db", str(db), "--provider", "offline"]),
                0,
            )
            self.assertEqual(cli_main(["memory", "workspace", "--db", str(db)]), 0)

            httpd = create_studio_server(root, db, host="127.0.0.1", port=0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()

            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                base = f"http://127.0.0.1:{port}"

                with opener.open(f"{base}/") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("nexus-agent Studio", resp.read().decode("utf-8"))

                with opener.open(f"{base}/api/health") as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")

                run_req = urllib.request.Request(
                    f"{base}/api/run",
                    data=json.dumps({"goal": "Verify studio goal", "provider": "offline"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(run_req) as resp:
                    run_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(run_data["status"], "completed")

                team_req = urllib.request.Request(
                    f"{base}/api/team-run",
                    data=json.dumps({"goal": "Verify studio team mode", "provider": "offline"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(team_req) as resp:
                    team_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(team_data["status"], "completed")
                    self.assertIn("APPROVED", team_data["reviewer_verdict"])

                with opener.open(f"{base}/api/state") as resp:
                    state = json.loads(resp.read().decode("utf-8"))
                    self.assertGreaterEqual(len(state["runs"]), 2)
                    self.assertGreaterEqual(len(state["memories"]), 1)

                cfg_req = urllib.request.Request(
                    f"{base}/api/config",
                    data=json.dumps({"gemini_api_key": "demo-key-value-not-real"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(cfg_req) as resp:
                    cfg_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(cfg_data["gemini_configured"])

                self.assertIn("GEMINI_API_KEY=demo-key-value-not-real", (root / ".env").read_text(encoding="utf-8"))
                with opener.open(f"{base}/api/state") as resp:
                    raw_state = resp.read().decode("utf-8")
                    self.assertNotIn("demo-key-value-not-real", raw_state)

                ws_req = urllib.request.Request(
                    f"{base}/api/run",
                    data=json.dumps({"goal": "Create app file", "provider": "offline", "workspace": "subapp"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(ws_req) as resp:
                    ws_data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ws_data["status"], "completed")

                # Verify /api/files and /api/download for default workspace
                with opener.open(f"{base}/api/files") as resp:
                    files_data = json.loads(resp.read().decode("utf-8"))
                    self.assertIn("sample.txt", files_data["files"])
                with opener.open(f"{base}/api/download?path=sample.txt") as resp:
                    self.assertEqual(resp.read().decode("utf-8"), "ok")
                with opener.open(f"{base}/api/preview?path=sample.txt") as resp:
                    self.assertEqual(resp.read().decode("utf-8"), "ok")
            finally:
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
