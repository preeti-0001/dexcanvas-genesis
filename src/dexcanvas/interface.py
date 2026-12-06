"""The only thing the finger selector and the manipulation policy share.

``ml/`` decides WHICH fingers; ``policy/`` learns HOW to use them. Neither imports the
other, they meet at a ``FingerConfig`` (a 5-bit mask over thumb..pinky).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .model import FINGERS


@dataclass(frozen=True)
class FingerConfig:
    fingers: tuple[str, ...]

    def __post_init__(self) -> None:
        bad = [f for f in self.fingers if f not in FINGERS]
        if bad or not self.fingers:
            raise ValueError(f"fingers must be a non-empty subset of {FINGERS}, got {self.fingers}")
        object.__setattr__(self, "fingers", tuple(f for f in FINGERS if f in self.fingers))

    @classmethod
    def parse(cls, text: str) -> "FingerConfig":
        return cls(tuple(s.strip() for s in text.replace("+", ",").split(",") if s.strip()))

    def mask(self) -> np.ndarray:
        return np.array([f in self.fingers for f in FINGERS], dtype=np.float32)

    @property
    def removed(self) -> tuple[str, ...]:
        return tuple(f for f in FINGERS if f not in self.fingers)

    def __len__(self) -> int:
        return len(self.fingers)

    def __str__(self) -> str:
        return "+".join(self.fingers)


def all_subsets() -> list[tuple[str, ...]]:
    """The 31 non-empty finger subsets, smallest first, canonical order inside each."""
    return [c for k in range(1, len(FINGERS) + 1) for c in combinations(FINGERS, k)]
