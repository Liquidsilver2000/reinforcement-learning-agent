"""Generate a reachable fictional 8×8 grid with walls and terminal hazards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Coord = tuple[int, int]


@dataclass(frozen=True)
class GridSpec:
    size: int
    start: Coord
    goal: Coord
    walls: tuple[Coord, ...]
    hazards: tuple[Coord, ...]
    step_penalty: float = -0.04
    hazard_penalty: float = -8.0
    goal_reward: float = 10.0
    timeout_penalty: float = -1.0
    max_steps: int = 100


def generate_grid(seed: int = 42) -> GridSpec:
    """Create a varied grid while preserving a safe path along row/column seven."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    rng = np.random.default_rng(seed)
    start = (7, 0)
    goal = (0, 7)
    candidates = [
        (row, column)
        for row in range(1, 7)
        for column in range(7)
        if (row, column) not in {start, goal}
    ]
    order = rng.permutation(len(candidates))
    walls = tuple(sorted(candidates[index] for index in order[:10]))
    remaining = [cell for cell in candidates if cell not in walls]
    hazard_order = rng.permutation(len(remaining))
    hazards = tuple(sorted(remaining[index] for index in hazard_order[:6]))
    return GridSpec(
        size=8,
        start=start,
        goal=goal,
        walls=walls,
        hazards=hazards,
    )
