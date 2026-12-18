"""CLI entry point for nexus-agent."""

from __future__ import annotations

import argparse
import json
import sys

from .engine import NexusAgent
from .llm import select_provider
from .memory import MemoryStore
from .server import create_studio_server
from .team import TeamCoordinator


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for nexus-agent."""
    parser = argparse.ArgumentParser(
        prog="nexus-agent",
        description="Goal-driven AI agent with persistent SQLite memory, sandboxed tools, Team Mode, and Web Studio.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a goal autonomously and persist trace + memory.")
    run_p.add_argument("goal", help="Goal description for NexusAgent.")
    run_p.add_argument("--root", default=".", help="Sandboxed workspace root.")
    run_p.add_argument("--db", default="nexus_memory.db", help="SQLite memory database path.")
    run_p.add_argument("--provider", default="auto", help="auto | offline | gemini | openai | ollama")

    team_p = sub.add_parser("team", help="Run multi-agent Planner -> Coder -> Reviewer workflow.")
    team_p.add_argument("goal", help="Goal description for the agent team.")
    team_p.add_argument("--root", default=".", help="Sandboxed workspace root.")
    team_p.add_argument("--db", default="nexus_memory.db", help="SQLite memory database path.")
    team_p.add_argument("--provider", default="auto", help="auto | offline | gemini | openai | ollama")
    team_p.add_argument("--revisions", type=int, default=1, help="Max coder revision loops.")

    serve_p = sub.add_parser("serve", help="Launch the NexusAgent Web Studio UI.")
    serve_p.add_argument("--root", default=".", help="Sandboxed workspace root.")
    serve_p.add_argument("--db", default="nexus_memory.db", help="SQLite memory database path.")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host.")
    serve_p.add_argument("--port", type=int, default=8787, help="Bind port.")

    mem_p = sub.add_parser("memory", help="Search persistent long-term memory.")
    mem_p.add_argument("query", help="Search keywords.")
    mem_p.add_argument("--db", default="nexus_memory.db", help="SQLite memory database path.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)

    if args.command == "run":
        agent = NexusAgent(
            workspace_root=args.root,
            memory_db=args.db,
            provider=select_provider(args.provider),
        )
        res = agent.run_goal(args.goal)
        print(
            json.dumps(
                {
                    "run_id": res.run_id,
                    "status": res.status,
                    "provider": res.provider,
                    "steps_executed": res.steps_executed,
                    "final_answer": res.final_answer,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res.status == "completed" else 1

    if args.command == "team":
        team = TeamCoordinator(
            workspace_root=args.root,
            memory_db=args.db,
            provider_name=args.provider,
            max_revisions=args.revisions,
        )
        res = team.run_goal(args.goal)
        print(
            json.dumps(
                {
                    "run_id": res.run_id,
                    "status": res.status,
                    "provider": res.provider,
                    "revisions": res.revisions,
                    "reviewer_verdict": res.reviewer_verdict,
                    "final_answer": res.final_answer,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if res.status == "completed" else 1

    if args.command == "serve":
        httpd = create_studio_server(args.root, args.db, host=args.host, port=args.port)
        print(f"nexus-agent Studio listening on http://{args.host}:{httpd.server_address[1]}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.shutdown()
        return 0

    if args.command == "memory":
        store = MemoryStore(args.db)
        print(json.dumps(store.search_memories(args.query), indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
