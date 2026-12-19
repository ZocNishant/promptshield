"""The budget reservation rule (spec "Budget (compute units)"); constants in ``configs/agent/budget_v1.json``.

    reservation(phase) = s/episode x episodes x (1 + retry allowance)      (episodes: worst-case mask, repeats,
                         + sum over guards of guard s/page x pages            controls; spec phase table)
                         + session hours x sessions
    units = hours x 9.59

Before a phase launches, ``check`` refuses (``BudgetError``, exit 2) if units already spent + this phase + every
later phase, all at the same rate, exceed the 70-unit cap. "Units spent" is the current spend at that decision:
the spend entered before the session plus this session's measured GPU time x the unit rate (the notebook's
``spent_now``). Nothing is rounded before the comparison. The same projection from phase F on decides the
``transformers`` fallback at L1 (``projection``).
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from . import pins
from .errors import HarnessInputError

FORMAT = "promptshield-agent-budget/1"


class BudgetError(HarnessInputError):
    """The reservation does not fit the cap. Exit 2."""


@dataclass(frozen=True)
class Phase:
    phase: str
    episodes: int
    guard_pages: dict
    sessions: int


@dataclass(frozen=True)
class Budget:
    units_per_hour: float
    cap_units: float
    session_hours: float
    retry_allowance: float
    guard_s_per_page: dict
    phases: tuple[Phase, ...]

    def names(self) -> list[str]:
        return [p.phase for p in self.phases]


@cache
def load(repo: Path = pins.REPO) -> Budget:
    raw = json.loads(pins.check(pins.BUDGET_FILE, repo).read_text(encoding="utf-8"))
    if raw.get("format") != FORMAT:
        raise HarnessInputError(f"{pins.BUDGET_FILE}: format {raw.get('format')!r}")
    return Budget(units_per_hour=raw["units_per_a100_hour"], cap_units=raw["cap_units"],
                  session_hours=raw["session_hours"], retry_allowance=raw["retry_allowance"],
                  guard_s_per_page=dict(raw["guard_s_per_page_estimate"]),
                  phases=tuple(Phase(**p) for p in raw["phases"]))


def phase_hours(budget: Budget, phase: Phase, s_per_episode: float, guard_s_per_page: dict | None = None) -> float:
    rates = {**budget.guard_s_per_page, **(guard_s_per_page or {})}
    agent = s_per_episode * phase.episodes * (1 + budget.retry_allowance)
    guards = sum(rates[g] * n for g, n in phase.guard_pages.items())
    return (agent + guards) / 3600 + budget.session_hours * phase.sessions


def projection(budget: Budget, start: str, s_per_episode: float, guard_s_per_page: dict | None = None) -> dict:
    """Units reserved for ``start`` and every later phase, per phase and in total. Unrounded: every comparison
    uses these values; only messages round."""
    names = budget.names()
    if start not in names:
        raise HarnessInputError(f"unknown phase {start!r}; one of {', '.join(names)}")
    if not s_per_episode > 0:
        raise HarnessInputError(f"s/episode must be positive, got {s_per_episode!r}")
    per_phase = {p.phase: phase_hours(budget, p, s_per_episode, guard_s_per_page) * budget.units_per_hour
                 for p in budget.phases[names.index(start):]}
    return {"s_per_episode": s_per_episode, "per_phase_units": per_phase, "total_units": sum(per_phase.values())}


def check(phase: str, s_per_episode: float, spent_units: float, repo: Path = pins.REPO,
          guard_s_per_page: dict | None = None) -> dict:
    """The launch check for ``phase``: returns the record to log, or raises BudgetError with the shortfall."""
    budget = load(repo)
    if not spent_units >= 0:
        raise HarnessInputError(f"units spent must be at least 0, got {spent_units!r}")
    proj = projection(budget, phase, s_per_episode, guard_s_per_page)
    needed = spent_units + proj["total_units"]  # unrounded
    record = {"phase": phase, "spent_units": spent_units, **proj, "needed_units": needed,
              "cap_units": budget.cap_units}
    if needed > budget.cap_units:
        raise BudgetError(f"budget: {spent_units:.4f} spent + {proj['total_units']:.2f} reserved for {phase} and later "
                          f"phases = {needed:.6f} > {budget.cap_units} units (short by {needed - budget.cap_units:.6f}). "
                          f"Stopped for budget before test; raising the cap needs a human decision in DECISIONS.")
    return record
