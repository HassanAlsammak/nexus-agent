"""Plan-Execute-Reflect-Verify autonomous agent execution engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import BaseLLM, select_provider
from .memory import MemoryStore
from .tools import SandboxToolbox

SYSTEM_PROMPT = (
    "You are NexusAgent, a disciplined goal-driven AI engineering assistant. "
    "Follow Plan -> Execute -> Verify: check persistent memory first, inspect files or run bounded "
    "checks using tools, verify results, save important lessons learned, and recover cleanly if a tool fails."
)


@dataclass
class AgentRunResult:
    """Structured result returned after running a goal through NexusAgent."""

    run_id: str
    goal: str
    provider: str
    status: str
    final_answer: str
    steps_executed: int
    recalled_memories: list[dict[str, Any]]


class NexusAgent:
    """Coordinates planning, sandboxed tool execution, reflection, verification, and SQLite memory."""

    def __init__(
        self,
        workspace_root: str | Path = ".",
        memory_db: str | Path = "nexus_memory.db",
        *,
        provider: BaseLLM | None = None,
        max_steps: int = 10,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory = MemoryStore(memory_db)
        self.toolbox = SandboxToolbox(self.workspace_root, self.memory)
        self.provider = provider or select_provider("auto")
        self.max_steps = max_steps

    def run_goal(self, goal: str) -> AgentRunResult:
        """Execute a user goal end-to-end with persistent step logging and verification."""
        run_id = self.memory.create_run(goal=goal, provider=self.provider.provider_name)
        recalled = self.memory.search_memories(goal, limit=3)

        self.memory.add_step(
            run_id,
            step_index=0,
            phase="plan",
            title="Decompose goal & recall relevant memory",
            observation=f"Retrieved {len(recalled)} relevant memory item(s) before execution.",
            passed=True,
        )

        context_note = ""
        if recalled:
            bullets = "\n".join(f"- [{m['topic']}] {m['content']}" for m in recalled)
            context_note = f"\n\nRelevant long-term memory:\n{bullets}"

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"Goal: {goal}{context_note}"}
        ]

        steps_executed = 0
        try:
            for idx in range(1, self.max_steps + 1):
                steps_executed = idx
                action = self.provider.step(messages, self.toolbox.definitions(), SYSTEM_PROMPT)

                if action.tool_name:
                    call_id = f"call_{idx - 1}"
                    messages.append(
                        {
                            "role": "assistant",
                            "content": action.content,
                            "tool_name": action.tool_name,
                            "tool_args": action.tool_args or {},
                            "thought_signature": action.thought_signature,
                        }
                    )
                    ok, output = self.toolbox.execute(action.tool_name, action.tool_args or {})
                    self.memory.add_step(
                        run_id,
                        step_index=idx,
                        phase="execute",
                        title=f"Tool: {action.tool_name}",
                        tool_name=action.tool_name,
                        tool_args=action.tool_args or {},
                        observation=output,
                        passed=ok,
                    )
                    if not ok:
                        self.memory.add_step(
                            run_id,
                            step_index=idx,
                            phase="reflect",
                            title=f"Recover from {action.tool_name} error",
                            observation=f"Tool failed; feeding error back for self-correction: {output}",
                            passed=False,
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": action.tool_name,
                            "tool_call_id": call_id,
                            "content": output,
                        }
                    )
                    continue

                final_text = action.content.strip() or "Goal completed."
                self.memory.add_step(
                    run_id,
                    step_index=idx,
                    phase="verify",
                    title="Verify final answer & persist run state",
                    observation="Final response produced without pending tool calls.",
                    passed=True,
                )
                self.memory.finish_run(run_id, "completed", final_text)
                return AgentRunResult(
                    run_id=run_id,
                    goal=goal,
                    provider=self.provider.provider_name,
                    status="completed",
                    final_answer=final_text,
                    steps_executed=steps_executed,
                    recalled_memories=recalled,
                )

            halt_msg = f"Stopped after reaching max_steps={self.max_steps}."
            self.memory.add_step(
                run_id,
                step_index=self.max_steps,
                phase="verify",
                title="Max steps reached",
                observation=halt_msg,
                passed=False,
            )
            self.memory.finish_run(run_id, "max_steps", halt_msg)
            return AgentRunResult(
                run_id=run_id,
                goal=goal,
                provider=self.provider.provider_name,
                status="max_steps",
                final_answer=halt_msg,
                steps_executed=steps_executed,
                recalled_memories=recalled,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.memory.add_step(
                run_id,
                step_index=steps_executed,
                phase="reflect",
                title="Unhandled execution error",
                observation=err_msg,
                passed=False,
            )
            self.memory.finish_run(run_id, "error", err_msg)
            return AgentRunResult(
                run_id=run_id,
                goal=goal,
                provider=self.provider.provider_name,
                status="error",
                final_answer=err_msg,
                steps_executed=steps_executed,
                recalled_memories=recalled,
            )
