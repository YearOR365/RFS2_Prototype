"""Guardrails for candidate model versions; training itself is out of scope."""

from __future__ import annotations

from dataclasses import dataclass, field


REQUIRED_SUITES = frozenset({"ru", "en", "zh", "reasoning"})


@dataclass(slots=True)
class EvaluationReport:
    candidate_id: str
    parent_version: str
    suite_results: dict[str, bool]
    metrics: dict[str, float] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def eligible_for_promotion(self) -> bool:
        """Require RU/EN/ZH and reasoning suites; all reported suites must pass."""
        return (
            REQUIRED_SUITES.issubset(self.suite_results)
            and all(self.suite_results.values())
            and not self.regressions
        )


def promotion_decision(report: EvaluationReport) -> tuple[bool, str]:
    missing = sorted(REQUIRED_SUITES - set(report.suite_results))
    if missing:
        return False, f"Missing required evaluation suites: {', '.join(missing)}."
    failed = [name for name, passed in report.suite_results.items() if not passed]
    if failed:
        return False, f"Failed evaluation suites: {', '.join(sorted(failed))}."
    if report.regressions:
        return False, f"Regressions detected: {', '.join(report.regressions)}."
    return True, "All required suites passed and no regressions were reported."
