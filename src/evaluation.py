"""Training/evaluation scenarios and independent metric summaries."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data.generate_data import GridSpec
from src.model import TrainingResult, episode_metrics, evaluate_policy, train_q_learning


@dataclass
class Scenario:
    slip: float
    training: TrainingResult
    evaluation: pd.DataFrame
    random_evaluation: pd.DataFrame
    metrics: dict[str, float | int]
    random_metrics: dict[str, float | int]


def run_scenario(
    spec: GridSpec,
    slip: float,
    seed: int = 42,
    training_episodes: int = 2_000,
    epsilon_start: float = 0.60,
    evaluation_seed: int = 2026,
) -> Scenario:
    training = train_q_learning(
        spec,
        slip,
        seed=seed,
        episodes=training_episodes,
        epsilon_start=epsilon_start,
    )
    evaluation = evaluate_policy(
        spec,
        slip,
        training.q_table,
        evaluation_seed=evaluation_seed,
        episodes=100,
        policy="greedy",
    )
    random_evaluation = evaluate_policy(
        spec,
        slip,
        None,
        evaluation_seed=evaluation_seed,
        episodes=100,
        policy="random",
    )
    return Scenario(
        slip=slip,
        training=training,
        evaluation=evaluation,
        random_evaluation=random_evaluation,
        metrics=episode_metrics(evaluation),
        random_metrics=episode_metrics(random_evaluation),
    )


def scenario_table(scenarios: list[Scenario], current_slip: float) -> pd.DataFrame:
    rows = []
    seen = set()
    for scenario in scenarios:
        if scenario.slip in seen:
            continue
        seen.add(scenario.slip)
        rows.append(
            {
                "method": f"Q-learning greedy · slip {scenario.slip:.0%}",
                "slip": scenario.slip,
                "success_rate": scenario.metrics["success_rate"],
                "mean_return": scenario.metrics["mean_return"],
                "mean_steps": scenario.metrics["mean_steps"],
                "timeout_rate": scenario.metrics["timeout_rate"],
                "hazard_rate": scenario.metrics["hazard_rate"],
                "training_episodes": scenario.training.episodes,
                "epsilon_start": scenario.training.epsilon_start,
            }
        )
        rows.append(
            {
                "method": f"Random policy · slip {scenario.slip:.0%}",
                "slip": scenario.slip,
                "success_rate": scenario.random_metrics["success_rate"],
                "mean_return": scenario.random_metrics["mean_return"],
                "mean_steps": scenario.random_metrics["mean_steps"],
                "timeout_rate": scenario.random_metrics["timeout_rate"],
                "hazard_rate": scenario.random_metrics["hazard_rate"],
                "training_episodes": 0,
                "epsilon_start": 1.0,
            }
        )
    return pd.DataFrame(rows)


def learning_frame(history: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    if not 5 <= window <= 500:
        raise ValueError("window must be between 5 and 500")
    frame = history.copy()
    frame["rolling_return"] = frame["return"].rolling(window, min_periods=1).mean()
    frame["rolling_success"] = frame["success"].rolling(window, min_periods=1).mean()
    return frame
