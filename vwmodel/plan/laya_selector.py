"""Laya (Convai System-1 decision engine) as the structured branch selector.

Laya answers typed questions (choice / score) over a structured state in one
forward pass, so the "pick a fantasy branch" step becomes a typed decision
instead of a hand written cost.

Verified against laya 0.4.30:
    agent = laya.Agent("convaiinnovations/laya")
    laya.decide(agent, state, questions={"branch": {
        "type": "choice",
        "instructions": "<the question>",
        "criteria": {label: description, ...}}},
        return_details=True)
  -> DecisionResult.values["branch"]["choice"], .confidence["branch"]

The checkpoint has to come from the HF hub; in this environment the mirror is
reachable but huggingface.co is not, and the process must write its cache inside
the workspace (the sandbox denies ~/.cache), so both are defaulted below.
"""
from __future__ import annotations

import os
from pathlib import Path

from vwmodel.plan.selector import Branch, CostSelector


class LayaSelector:
    name = "laya"

    def __init__(self, model_id: str = "convaiinnovations/laya", device: str | None = None,
                 min_confidence: float | None = None, fallback: CostSelector | None = None,
                 hf_endpoint: str | None = "https://hf-mirror.com",
                 hf_home: str | None = None):
        self.model_id = model_id
        self.device = device
        self.min_confidence = min_confidence
        self.fallback = fallback or CostSelector()
        self.hf_endpoint = hf_endpoint
        self.hf_home = hf_home or str(Path.cwd() / "_hf_cache")
        self._agent = None
        self._laya = None
        self.last_backend = "unknown"
        self.last_confidence = float("nan")
        self.last_error = ""

    def _ensure(self) -> bool:
        if self._agent is not None:
            return True
        try:
            if self.hf_endpoint:
                os.environ.setdefault("HF_ENDPOINT", self.hf_endpoint)
            os.environ.setdefault("HF_HOME", self.hf_home)
            import laya

            kwargs = {"device": self.device} if self.device else {}
            self._agent = laya.Agent(self.model_id, **kwargs)
            self._laya = laya
            return True
        except Exception as exc:                      # offline / not installed
            self.last_error = repr(exc)
            return False

    def select(self, branches: list[Branch], goal: str = "pick the branch that best reaches the goal") -> int:
        if not self._ensure():
            self.last_backend = "fallback:load"
            return self.fallback.select(branches)
        criteria = {str(b.id): b.description for b in branches}
        questions = {"branch": {"type": "choice", "instructions": goal, "criteria": criteria}}
        state = "Candidate futures for a rigid-body physics scene. " + \
                " ".join(f"branch {b.id}: {b.description}." for b in branches)
        try:
            res = self._laya.decide(self._agent, state, questions=questions, return_details=True)
            choice = res.values["branch"]["choice"]
            conf = float(res.confidence.get("branch", float("nan")))
            self.last_confidence = conf
            self.last_backend = "laya"
            if self.min_confidence is not None and conf < self.min_confidence:
                self.last_backend = f"fallback:low_conf({conf:.3f})"
                return self.fallback.select(branches)
            return int(choice)
        except Exception as exc:
            self.last_backend = f"fallback:decide({type(exc).__name__})"
            self.last_error = repr(exc)
            return self.fallback.select(branches)
