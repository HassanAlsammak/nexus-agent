# nexus-agent

**Goal-driven AI agent runtime with persistent SQLite memory, Plan-Execute-Reflect-Verify execution, multi-agent Team Mode (Planner + Coder + Reviewer), web search, allowlisted dev commands, multi-workspace support, and an interactive Web Studio.**

---

## Key Capabilities

- **Solo & Team Mode (`NexusAgent` / `TeamCoordinator`)**: Run a single Plan → Execute → Reflect → Verify loop, or coordinate **Planner → Coder → Reviewer** agents with automatic revision cycles on reviewer feedback.
- **Multi-Workspace Web Studio & File Downloads**: Pick or create any project workspace folder directly from the UI (`http://127.0.0.1:8787`), inspect generated files, and download outputs with one click.
- **Persistent SQLite Memory (`MemoryStore`)**: Stores runs, execution steps, and searchable long-term memory across sessions.
- **Sandboxed Toolset (`SandboxToolbox`)**:
  - Workspace tools: `list_files`, `read_file`, `write_file`, `search_code` (strictly confined to workspace root, `.env` files blocked)
  - Execution & VCS: `run_python`, `run_tests`, `run_dev_command` (allowlisted `python`, `node`, `npm`, `git`, `pytest` without `shell=True`), `git_inspect`
  - Web & Memory: `web_search`, SSRF-protected `fetch_url`, `recall_memory`, `save_memory`
- **Multi-Provider Engine**: Works with **Google Gemini (`gemini-3.5-flash-lite`)**, **OpenAI-compatible APIs**, **Ollama**, and an **Offline Planner** for deterministic demos and CI.

---

## Quick Start

```bash
PYTHONPATH=src python -m nexus_agent serve --port 8787
```

Open `http://127.0.0.1:8787` to run Solo or Team Mode goals across workspaces, configure your local `.env` API key in the UI, and download generated project files.

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## License

MIT — see [LICENSE](LICENSE).
