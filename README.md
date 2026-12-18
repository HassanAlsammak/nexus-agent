# nexus-agent

**Goal-driven AI agent runtime with persistent SQLite memory, Plan-Execute-Reflect-Verify execution, multi-agent Team Mode (Planner + Coder + Reviewer), sandboxed tools, and an interactive Web Studio.**

---

## Key Capabilities

- **Solo & Team Mode (`NexusAgent` / `TeamCoordinator`)**: Run a single Plan → Execute → Reflect → Verify loop, or coordinate **Planner → Coder → Reviewer** agents with automatic revision cycles on reviewer feedback.
- **Persistent SQLite Memory (`MemoryStore`)**: Stores runs, execution steps, and searchable long-term memory across sessions.
- **Sandboxed Toolset (`SandboxToolbox`)**:
  - Workspace tools: `list_files`, `read_file`, `write_file`, `search_code` (strictly confined to `workspace_root`)
  - Verification & VCS: `run_python`, `run_tests` (`unittest` discovery), `git_inspect` (`status`, `diff`, `log`)
  - Web & Memory: SSRF-protected `fetch_url` (blocks private/loopback IPs), `recall_memory`, `save_memory`
- **Multi-Provider Engine**: Works with **Google Gemini (`GEMINI_API_KEY`)**, **OpenAI-compatible APIs (`OPENAI_API_KEY`)**, **Ollama**, and an **Offline Planner** for deterministic demos and CI.
- **Web Studio & Docker Ready**: Launch the browser UI at `http://127.0.0.1:8787` (supports both Solo and Team Mode) or deploy via `Dockerfile`.

---

## Quick Start

### 1. Run Solo or Team Mode from CLI

```bash
# Solo Plan-Execute-Verify run
PYTHONPATH=src python -m nexus_agent run "Inspect this repository and verify Python runtime"

# Multi-agent Planner -> Coder -> Reviewer run
PYTHONPATH=src python -m nexus_agent team "Audit repository structure and tests"
```

### 2. Launch the Web Studio

```bash
PYTHONPATH=src python -m nexus_agent serve --port 8787
```

Open `http://127.0.0.1:8787` to run Solo or Team Mode goals, inspect step phases (`PLAN`, `EXECUTE`, `REFLECT`, `VERIFY`), and browse persistent memory.

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## License

MIT — see [LICENSE](LICENSE).
