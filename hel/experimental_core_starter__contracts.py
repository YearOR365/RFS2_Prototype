"""Interfaces where trained models and real tools will be connected later."""

from __future__ import annotations

from typing import Protocol

from .experimental_core_starter__models import Action, ActionResult, Decision, Review, StateUpdate, TaskWorkspace


class ReasoningEngine(Protocol):
    def propose(self, workspace: TaskWorkspace, feedback: list[str] | None = None) -> StateUpdate:
        """Produce a proposed state update; do not mutate the workspace directly."""


class Critic(Protocol):
    def review(self, workspace: TaskWorkspace, update: StateUpdate) -> Review:
        """Check structure, evidence discipline and logical consistency."""


class MetaController(Protocol):
    def decide(self, workspace: TaskWorkspace, update: StateUpdate, review: Review) -> Decision:
        """Choose the next cognitive action."""


class ActionExecutor(Protocol):
    def execute(self, action: Action, workspace: TaskWorkspace, target_id: str | None = None) -> ActionResult:
        """Execute retrieval/tests through explicitly permitted tools."""


class WeightFamilyStore(Protocol):
    """Adapter contract for the project's unified RFS2 weight family.

    This is intentionally not implemented here: the actual RFS2 API must be
    inspected before writing an adapter, rather than guessed.
    """

    def get_active_version(self, component_id: str) -> str:
        ...

    def create_candidate_version(
        self,
        component_id: str,
        parent_version: str,
        artifact_ref: str,
        metadata: dict[str, object],
    ) -> str:
        ...

    def promote_candidate(self, component_id: str, candidate_version: str, evaluation_ref: str) -> None:
        ...
