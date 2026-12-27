"""Deterministic fallback controller; replace or augment after training."""

from __future__ import annotations

from .experimental_core_starter__models import Action, Decision, Review, StateUpdate, TaskWorkspace


class RuleBasedMetaController:
    """A safe baseline policy, not an intelligent learned controller."""

    def __init__(self, *, max_cycles: int = 4) -> None:
        if max_cycles < 1:
            raise ValueError("max_cycles must be at least 1")
        self.max_cycles = max_cycles

    def decide(self, workspace: TaskWorkspace, update: StateUpdate, review: Review) -> Decision:
        if not review.accepted:
            return Decision(Action.REVISE, "The proposed update failed structural review.")

        action = update.suggested_action
        if action in {Action.RETRIEVE, Action.TEST, Action.REVISE, Action.ABSTAIN}:
            return Decision(action, update.rationale or f"Reasoner requested {action.value}.")

        if action == Action.ANSWER:
            return Decision(Action.ANSWER, update.rationale or "The reasoner proposes a final answer.")

        if workspace.cycle_index >= self.max_cycles:
            return Decision(Action.ABSTAIN, "The cognitive cycle budget has been exhausted.")

        return Decision(Action.CONTINUE, update.rationale or "Continue with another reasoning pass.")
