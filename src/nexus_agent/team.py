"""Multi-agent Planner -> Coder -> Reviewer coordinator with revision loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .engine import NexusAgent
from .llm import BaseLLM, OfflinePlannerLLM, select_provider
from .memory import MemoryStore


@dataclass
class TeamRunResult:
    """Consolidated output from a Planner -> Coder -> Reviewer execution."""

    run_id: str
    goal: str
    status: str
    provider: str
    plan: str
    coder_summary: str
    reviewer_verdict: str
    revisions: int
    final_answer: str


class TeamCoordinator:
    """Orchestrates three specialized agents (Planner, Coder, Reviewer) over shared memory."""

    def __init__(
        self,
        workspace_root: str | Path = ".",
        memory_db: str | Path = "nexus_memory.db",
        *,
        provider_name: str = "auto",
        api_key: str | None = None,
        planner_llm: BaseLLM | None = None,
        coder_llm: BaseLLM | None = None,
        reviewer_llm: BaseLLM | None = None,
        max_revisions: int = 1,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.memory_db = Path(memory_db)
        self.memory = MemoryStore(self.memory_db)
        self.provider_name = provider_name
        self.max_revisions = max(0, max_revisions)

        base_provider = select_provider(provider_name, api_key=api_key)
        is_offline = isinstance(base_provider, OfflinePlannerLLM)

        self.planner_llm = planner_llm or (
            OfflinePlannerLLM(role="planner") if is_offline else base_provider
        )
        self.coder_llm = coder_llm or (
            OfflinePlannerLLM(role="coder") if is_offline else select_provider(provider_name, api_key=api_key)
        )
        self.reviewer_llm = reviewer_llm or (
            OfflinePlannerLLM(role="reviewer") if is_offline else select_provider(provider_name, api_key=api_key)
        )

    def run_goal(self, goal: str) -> TeamRunResult:
        """Execute Planner -> Coder -> Reviewer with optional revision cycles."""
        team_run_id = self.memory.create_run(goal=f"[TEAM] {goal}", provider=self.planner_llm.provider_name)

        planner = NexusAgent(
            workspace_root=self.workspace_root,
            memory_db=self.memory_db,
            provider=self.planner_llm,
            max_steps=6,
        )
        plan_res = planner.run_goal(
            f"As PLANNER, decompose this goal into clear verification steps (do not edit files): {goal}"
        )
        self.memory.add_step(
            team_run_id,
            step_index=1,
            phase="plan",
            title="Planner agent decomposed goal",
            observation=plan_res.final_answer,
            passed=plan_res.status == "completed",
        )

        coder = NexusAgent(
            workspace_root=self.workspace_root,
            memory_db=self.memory_db,
            provider=self.coder_llm,
            max_steps=10,
        )
        reviewer = NexusAgent(
            workspace_root=self.workspace_root,
            memory_db=self.memory_db,
            provider=self.reviewer_llm,
            max_steps=6,
        )

        feedback = ""
        revisions = 0
        coder_summary = ""
        reviewer_verdict = ""

        for attempt in range(self.max_revisions + 1):
            revision_note = f"\n\nAddress reviewer feedback:\n{feedback}" if feedback else ""
            coder_res = coder.run_goal(
                f"As CODER, implement and test the plan for goal: {goal}\n\nPlan:\n{plan_res.final_answer}{revision_note}"
            )
            coder_summary = coder_res.final_answer
            self.memory.add_step(
                team_run_id,
                step_index=2 + attempt * 2,
                phase="execute",
                title=f"Coder agent pass #{attempt + 1}",
                observation=coder_summary,
                passed=coder_res.status == "completed",
            )

            review_res = reviewer.run_goal(
                "As REVIEWER, inspect workspace files/tests and reply starting with 'APPROVED:' "
                f"if satisfied, or 'REVISION_NEEDED:' with concrete fixes.\n\nGoal: {goal}\nCoder summary:\n{coder_summary}"
            )
            reviewer_verdict = review_res.final_answer
            approved = reviewer_verdict.strip().upper().startswith("APPROVED")
            self.memory.add_step(
                team_run_id,
                step_index=3 + attempt * 2,
                phase="verify" if approved else "reflect",
                title=f"Reviewer agent verdict #{attempt + 1}",
                observation=reviewer_verdict,
                passed=approved,
            )

            if approved or attempt >= self.max_revisions:
                break
            feedback = reviewer_verdict
            revisions += 1

        status = "completed" if reviewer_verdict.strip().upper().startswith("APPROVED") else "needs_review"
        final_answer = (
            f"Team Verdict ({status}, revisions={revisions}):\n"
            f"- Planner: {plan_res.final_answer}\n"
            f"- Coder: {coder_summary}\n"
            f"- Reviewer: {reviewer_verdict}"
        )
        self.memory.finish_run(team_run_id, status, final_answer)

        return TeamRunResult(
            run_id=team_run_id,
            goal=goal,
            status=status,
            provider=self.planner_llm.provider_name,
            plan=plan_res.final_answer,
            coder_summary=coder_summary,
            reviewer_verdict=reviewer_verdict,
            revisions=revisions,
            final_answer=final_answer,
        )
