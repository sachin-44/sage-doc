"""Interfaces for the two model roles.

Reader   : question + evidence -> draft answer (short text)
Verifier : question + draft + evidence -> per-claim support scores, best evidence box,
           and which evidence items contain instructions aimed at the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from sagedoc.agent.views import EvidenceView
from sagedoc.types import VerifierOutput


class Reader(ABC):
    @abstractmethod
    def draft(self, question: str, views: list[EvidenceView]) -> str: ...

    def sample_draft(self, question: str, views: list[EvidenceView], temperature: float) -> str:
        """A stochastic draft, for self-consistency scoring. Default: deterministic draft."""
        return self.draft(question, views)

    def rewrite_query(self, question: str, draft: str) -> str:
        """Query used by retrieve_more. Default: question plus the current draft's words."""
        return f"{question} {draft}".strip()


class Verifier(ABC):
    @abstractmethod
    def verify(self, question: str, draft: str, views: list[EvidenceView]) -> VerifierOutput: ...

    def sample_verify(self, question: str, draft: str, views: list[EvidenceView], temperature: float) -> VerifierOutput:
        return self.verify(question, draft, views)
