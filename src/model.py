"""Actual stochastic grid dynamics, tabular Q-learning, and frozen-policy evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.generate_data import Coord, GridSpec
from src.preprocessing import goal_reachable, state_index, validate_grid

ACTION_NAMES = ["up", "right", "down", "left"]
ACTION_DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_ARROWS = ["↑", "→", "↓", "←"]


@dataclass(frozen=True)
class StepResult:
    next_state: Coord
    reward: float
    done: bool
    outcome: str
    applied_action: int


@dataclass
class TrainingResult:
    q_table: np.ndarray
    history: pd.DataFrame
    seed: int
    slip: float
    epsilon_start: float
    episodes: int


class GridWorld:
    def __init__(self, spec: GridSpec, slip: float = 0.0):
        validate_grid(spec)
        if not goal_reachable(spec):
            raise ValueError("Goal is unreachable through safe cells")
        if not 0 <= slip <= 0.5:
            raise ValueError("slip must be between 0 and 0.5")
        self.spec = spec
        self.slip = float(slip)

    def reset(self) -> Coord:
        return self.spec.start

    def step(self, state: Coord, action: int, rng: np.random.Generator, step_number: int) -> StepResult:
        if not 0 <= action < 4:
            raise ValueError("action must be 0=up, 1=right, 2=down, or 3=left")
        if not 1 <= step_number <= self.spec.max_steps:
            raise ValueError("step_number must be within the 100-step episode")
        applied = action
        if rng.random() < self.slip:
            applied = (action - 1) % 4 if rng.random() < 0.5 else (action + 1) % 4
        dr, dc = ACTION_DELTAS[applied]
        candidate = (
            int(np.clip(state[0] + dr, 0, self.spec.size - 1)),
            int(np.clip(state[1] + dc, 0, self.spec.size - 1)),
        )
        next_state = state if candidate in self.spec.walls else candidate
        if next_state in self.spec.hazards:
            return StepResult(next_state, self.spec.hazard_penalty, True, "hazard", applied)
        if next_state == self.spec.goal:
            return StepResult(next_state, self.spec.goal_reward, True, "goal", applied)
        if step_number == self.spec.max_steps:
            return StepResult(next_state, self.spec.timeout_penalty, True, "timeout", applied)
        return StepResult(next_state, self.spec.step_penalty, False, "moving", applied)


def q_update(
    q_table: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    done: bool,
    alpha: float,
    gamma: float,
) -> float:
    """One tabular update with exactly zero bootstrap target after termination."""
    future = 0.0 if done else float(np.max(q_table[next_state]))
    updated = q_table[state, action] + alpha * (reward + gamma * future - q_table[state, action])
    q_table[state, action] = updated
    return float(updated)


def greedy_action(q_table: np.ndarray, state: int) -> int:
    return int(np.argmax(q_table[state]))


def train_q_learning(
    spec: GridSpec,
    slip: float,
    seed: int = 42,
    episodes: int = 2_000,
    epsilon_start: float = 0.60,
    alpha: float = 0.15,
    gamma: float = 0.95,
) -> TrainingResult:
    if not 500 <= episodes <= 10_000:
        raise ValueError("episodes must be between 500 and 10,000")
    if not 0.05 <= epsilon_start <= 1.0:
        raise ValueError("epsilon_start must be between 0.05 and 1.0")
    if not 0 < alpha <= 1 or not 0 <= gamma < 1:
        raise ValueError("alpha must be in (0,1] and gamma in [0,1)")
    env = GridWorld(spec, slip)
    q_table = np.zeros((spec.size * spec.size, 4), dtype=float)
    rows = []
    for episode in range(episodes):
        epsilon = max(0.02, epsilon_start * (1 - episode / episodes) + 0.02 * (episode / episodes))
        rng = np.random.default_rng(seed + episode)
        state = env.reset()
        total_return = 0.0
        outcome = "timeout"
        for step_number in range(1, spec.max_steps + 1):
            state_id = state_index(spec, state)
            action = int(rng.integers(4)) if rng.random() < epsilon else greedy_action(q_table, state_id)
            result = env.step(state, action, rng, step_number)
            next_id = state_index(spec, result.next_state)
            q_update(
                q_table,
                state_id,
                action,
                result.reward,
                next_id,
                result.done,
                alpha,
                gamma,
            )
            total_return += result.reward
            state = result.next_state
            outcome = result.outcome
            if result.done:
                break
        rows.append(
            {
                "episode": episode,
                "epsilon": epsilon,
                "return": total_return,
                "steps": step_number,
                "success": outcome == "goal",
                "outcome": outcome,
            }
        )
    return TrainingResult(q_table, pd.DataFrame(rows), seed, slip, epsilon_start, episodes)


def replay_episode(
    spec: GridSpec,
    slip: float,
    q_table: np.ndarray | None,
    evaluation_seed: int,
    policy: str = "greedy",
) -> list[dict]:
    """Replay one bounded episode without changing Q values."""
    if policy not in {"greedy", "random"}:
        raise ValueError("policy must be greedy or random")
    env = GridWorld(spec, slip)
    rng = np.random.default_rng(evaluation_seed)
    state = env.reset()
    frames = [
        {
            "step": 0,
            "state": state,
            "action": "",
            "reward": 0.0,
            "return": 0.0,
            "outcome": "start",
        }
    ]
    total_return = 0.0
    outcome = "timeout"
    for step_number in range(1, spec.max_steps + 1):
        state_id = state_index(spec, state)
        action = greedy_action(q_table, state_id) if policy == "greedy" else int(rng.integers(4))
        result = env.step(state, action, rng, step_number)
        total_return += result.reward
        state = result.next_state
        outcome = result.outcome
        frames.append(
            {
                "step": step_number,
                "state": state,
                "action": ACTION_NAMES[result.applied_action],
                "reward": result.reward,
                "return": total_return,
                "outcome": outcome,
            }
        )
        if result.done:
            break
    return frames


def evaluate_policy(
    spec: GridSpec,
    slip: float,
    q_table: np.ndarray | None,
    evaluation_seed: int = 2026,
    episodes: int = 100,
    policy: str = "greedy",
) -> pd.DataFrame:
    """Evaluate frozen policies with disjoint, reproducible per-episode seeds."""
    if episodes != 100:
        raise ValueError("The guided experiment uses exactly 100 evaluation episodes")
    rows = []
    for episode in range(episodes):
        seed = evaluation_seed + episode
        frames = replay_episode(spec, slip, q_table, seed, policy)
        final = frames[-1]
        rows.append(
            {
                "episode": episode,
                "evaluation_seed": seed,
                "return": final["return"],
                "success": final["outcome"] == "goal",
                "steps": final["step"],
                "outcome": final["outcome"],
            }
        )
    return pd.DataFrame(rows)


def episode_metrics(episodes: pd.DataFrame) -> dict[str, float | int]:
    successes = episodes.loc[episodes["success"]]
    return {
        "success_rate": float(episodes["success"].mean()),
        "mean_return": float(episodes["return"].mean()),
        "median_return": float(episodes["return"].median()),
        "mean_steps": float(episodes["steps"].mean()),
        "mean_success_steps": float(successes["steps"].mean()) if len(successes) else float("nan"),
        "timeout_rate": float((episodes["outcome"] == "timeout").mean()),
        "hazard_rate": float((episodes["outcome"] == "hazard").mean()),
        "episodes": len(episodes),
    }
