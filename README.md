# nexus-agent

**Goal-driven AI agent runtime with persistent SQLite memory, Plan-Execute-Reflect-Verify execution, sandboxed workspace tools, multi-provider LLM support, and an interactive Web Studio.**

---

## Key Capabilities

- **Plan-Execute-Reflect-Verify Loop (`NexusAgent`)**: Recalls relevant past knowledge before planning, executes bounded workspace & Python tools, logs reflection steps when a tool fails so the model can self-correct, and verifies completion.
- **Persistent SQLite Memory (`MemoryStore`)**: Stores every run, execution step, and searchable long-term memory across sessions.
- **Sandboxed Tool Execution (`SandboxToolbox`)**: Path-confined `list_files`, `read_file`, `write_file`, bounded `run_python` subprocesses, and `recall_memory` / `save_memory`.
- **Multi-Provider Engine**: Connects natively to **Google Gemini (`GEMINI_API_KEY`)**, **OpenAI-compatible APIs (`OPENAI_API_KEY`)**, **Ollama** (local models), plus an **Offline Planner** for deterministic demos and CI tests.
- **Web Studio & Docker Ready**: Launch the browser UI at `http://127.0.0.1:8787` or deploy via `Dockerfile`.

---

## Quick Start

### 1. Run a goal from CLI

```bash
# Uses GEMINI_API_KEY or OPENAI_API_KEY automatically if set, otherwise runs offline planner
PYTHONPATH=src python -m nexus_agent run "Inspect this repository and verify Python runtime"
```

### 2. Launch the Web Studio

```bash
PYTHONPATH=src python -m nexus_agent serve --port 8787
```

Open `http://127.0.0.1:8787` to submit goals, watch step phases (`PLAN`, `EXECUTE`, `REFLECT`, `VERIFY`), and inspect persistent memory.

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## License

MIT — see [LICENSE](LICENSE).
