"""Orchestration for the experimental cognitive cycle."""

from __future__ import annotations

from dataclasses import dataclass, field

from .experimental_core_starter__contracts import ActionExecutor, Critic, MetaController, ReasoningEngine
from .experimental_core_starter__models import Action, Decision, TaskWorkspace
from .experimental_core_starter__workspace import apply_update, record_event


@dataclass(slots=True)
class RunResult:
    workspace: TaskWorkspace
    final_decision: Decision
    decisions: list[Decision] = field(default_factory=list)


class CognitiveLoop:
    def __init__(
        self,
        reasoner: ReasoningEngine,
        critic: Critic,
        controller: MetaController,
        executor: ActionExecutor | None = None,
        *,
        max_cycles: int = 4,
    ) -> None:
        self.reasoner = reasoner
        self.critic = critic
        self.controller = controller
        self.executor = executor
        self.max_cycles = max_cycles

    def run(self, workspace: TaskWorkspace) -> RunResult:
        feedback: list[str] = []
        decisions: list[Decision] = []

        for _ in range(self.max_cycles + 1):
            proposal = self.reasoner.propose(workspace, feedback=feedback or None)
            review = self.critic.review(workspace, proposal)
            decision = self.controller.decide(workspace, proposal, review)
            decisions.append(decision)

            if not review.accepted:
                feedback = list(review.issues)
                record_event(
                    workspace,
                    "PROPOSAL_REJECTED",
                    {"issues": review.issues, "reason": decision.reason},
                )
                if decision.action == Action.REVISE:
                    continue
                break

            apply_update(workspace, proposal)
            feedback = []

            if decision.action in {Action.RETRIEVE, Action.TEST}:
                if self.executor is None:
                    record_event(workspace, "ACTION_UNAVAILABLE", {"action": decision.action.value})
                    final = Decision(Action.ABSTAIN, "No action executor is connected.")
                    record_event(workspace, "TASK_FINISHED", {"action": final.action.value, "reason": final.reason})
                    workspace.status = "FINISHED"
                    return RunResult(workspace, final, decisions)

                result = self.executor.execute(decision.action, workspace, decision.target_id)
                record_event(
                    workspace,
                    "ACTION_EXECUTED",
                    {"action": decision.action.value, "succeeded": result.succeeded, "summary": result.summary},
                )
                has_update = bool(
                    result.update.add_nodes
                    or result.update.add_edges
                    or result.update.slot_updates
                    or result.update.node_status_updates
                )
                if has_update:
                    action_review = self.critic.review(workspace, result.update)
                    if action_review.accepted:
                        apply_update(workspace, result.update, actor="executor")
                    else:
                        record_event(
                            workspace,
                            "ACTION_RESULT_REJECTED",
                            {"issues": action_review.issues, "action": decision.action.value},
                        )
                        feedback = list(action_review.issues)
                if not result.succeeded:
                    feedback = [f"Action {decision.action.value} failed: {result.summary}"]
                continue

            if decision.action in {Action.ANSWER, Action.ABSTAIN}:
                workspace.status = "FINISHED"
                record_event(workspace, "TASK_FINISHED", {"action": decision.action.value, "reason": decision.reason})
                return RunResult(workspace, decision, decisions)

            if decision.action == Action.REVISE:
                feedback = [decision.reason]
                continue

        final = Decision(Action.ABSTAIN, "The cycle limit was reached without a justified completion.")
        workspace.status = "FINISHED"
        record_event(workspace, "TASK_FINISHED", {"action": final.action.value, "reason": final.reason})
        return RunResult(workspace, final, decisions)
