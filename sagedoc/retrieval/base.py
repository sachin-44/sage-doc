"""Common interface every retriever follows."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from sagedoc.types import Page

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Retriever(ABC):
    name: str = "base"

    @abstractmethod
    def index(self, pages: list[Page]) -> None: ...

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[Page, float]]:
        """Return up to k (page, score) pairs, best first."""
