"""Structured branch selection (design doc 10.3).

The world model produces K fantasy rollouts; a Selector picks one.  Any backend
(argmin cost, CEM, or Laya) implements the same tiny protocol so the planner
does not care which one is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Branch:
    id: int
    description: str
    cost: float
    feasible: bool = True
    meta: dict = field(default_factory=dict)


class Selector(Protocol):
    name: str

    def select(self, branches: list[Branch], goal: str = ...) -> int: ...


class CostSelector:
    """Baseline: pick the lowest cost feasible branch."""

    name = "cost"

    def select(self, branches: list[Branch], goal: str = "") -> int:
        ok = [b for b in branches if b.feasible] or branches
        return min(ok, key=lambda b: b.cost).id
