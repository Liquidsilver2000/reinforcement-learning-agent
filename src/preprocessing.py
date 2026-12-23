"""Grid validation, reachability, and cell metadata."""

from __future__ import annotations

from collections import deque

import pandas as pd

from data.generate_data import Coord, GridSpec


def validate_grid(spec: GridSpec) -> None:
    if spec.size != 8:
        raise ValueError("This demonstration requires an 8 by 8 grid")
    cells = [spec.start, spec.goal, *spec.walls, *spec.hazards]
    if any(not 0 <= row < spec.size or not 0 <= column < spec.size for row, column in cells):
        raise ValueError("Grid coordinates must be inside the 8 by 8 environment")
    if set(spec.walls).intersection(spec.hazards):
        raise ValueError("Walls and hazards must be disjoint")
    if spec.start in spec.walls or spec.start in spec.hazards:
        raise ValueError("Start cannot be blocked")
    if spec.goal in spec.walls or spec.goal in spec.hazards:
        raise ValueError("Goal must be reachable and cannot be blocked")
    if spec.max_steps != 100:
        raise ValueError("The bounded demonstration requires a 100-step limit")
    if spec.step_penalty >= 0 or spec.hazard_penalty >= 0 or spec.goal_reward <= 0:
        raise ValueError("Reward signs are inconsistent with the task")


def goal_reachable(spec: GridSpec) -> bool:
    """BFS through safe cells only; walls and terminal hazards are excluded."""
    queue = deque([spec.start])
    visited = {spec.start}
    while queue:
        row, column = queue.popleft()
        if (row, column) == spec.goal:
            return True
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            candidate = (row + dr, column + dc)
            if (
                0 <= candidate[0] < spec.size
                and 0 <= candidate[1] < spec.size
                and candidate not in visited
                and candidate not in spec.walls
                and candidate not in spec.hazards
            ):
                visited.add(candidate)
                queue.append(candidate)
    return False


def cell_frame(spec: GridSpec) -> pd.DataFrame:
    rows = []
    for row in range(spec.size):
        for column in range(spec.size):
            coord = (row, column)
            if coord == spec.start:
                kind = "start"
            elif coord == spec.goal:
                kind = "goal"
            elif coord in spec.walls:
                kind = "wall"
            elif coord in spec.hazards:
                kind = "hazard"
            else:
                kind = "open"
            reward = spec.step_penalty
            if kind == "goal":
                reward = spec.goal_reward
            elif kind == "hazard":
                reward = spec.hazard_penalty
            rows.append(
                {
                    "row": row,
                    "column": column,
                    "state_index": row * spec.size + column,
                    "kind": kind,
                    "step_reward": reward,
                }
            )
    return pd.DataFrame(rows)


def state_index(spec: GridSpec, coord: Coord) -> int:
    return coord[0] * spec.size + coord[1]


def state_coord(spec: GridSpec, index: int) -> Coord:
    return divmod(index, spec.size)
