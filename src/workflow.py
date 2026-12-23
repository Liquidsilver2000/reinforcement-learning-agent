"""Reproducible RL settings, evaluation filters, and exports."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

DEFAULT_SETTINGS: dict[str, Any] = {
    "seed": 42,
    "training_episodes": 2_000,
    "epsilon_start": 0.60,
    "slip": 0.0,
    "workflow": "1 · Inputs",
    "result_filter": "Q-learning episodes",
    "selected_episode": 0,
    "replay_policy": "greedy",
    "replay_step": 0,
    "playing": False,
}
RESULT_FILTERS = [
    "Q-learning episodes",
    "Random-policy episodes",
    "Successes",
    "Failures",
    "Timeouts",
    "Hazards",
    "All episodes",
]


def reset_settings() -> dict[str, Any]:
    return DEFAULT_SETTINGS.copy()


def settings_changes(current: dict[str, Any], reference: dict[str, Any] | None = None) -> list[str]:
    base = reset_settings() if reference is None else reference
    labels = {
        "seed": "random seed",
        "training_episodes": "training episodes",
        "epsilon_start": "initial exploration",
        "slip": "movement slip",
    }
    changes = []
    for key, label in labels.items():
        if current.get(key) != base.get(key):
            before = base.get(key)
            after = current.get(key)
            if key == "training_episodes":
                before = f"{before:,} episodes"
                after = f"{after:,} episodes"
            elif key == "epsilon_start":
                before = f"{before:.2f}"
                after = f"{after:.2f}"
            elif key == "slip":
                before = f"{before:.0%}"
                after = f"{after:.0%}"
            changes.append(f"{label}: {before} → {after}")
    return changes


def filter_results(results: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if filter_name == "All episodes":
        return results.copy()
    if filter_name == "Q-learning episodes":
        return results.loc[results["policy"] == "greedy"].copy()
    if filter_name == "Random-policy episodes":
        return results.loc[results["policy"] == "random"].copy()
    if filter_name == "Successes":
        return results.loc[results["success"]].copy()
    if filter_name == "Failures":
        return results.loc[~results["success"]].copy()
    if filter_name == "Timeouts":
        return results.loc[results["outcome"] == "timeout"].copy()
    if filter_name == "Hazards":
        return results.loc[results["outcome"] == "hazard"].copy()
    raise ValueError(f"Unknown result filter: {filter_name}")


def results_to_csv(results: pd.DataFrame) -> bytes:
    ordered = [
        "episode", "evaluation_seed", "policy", "slip", "return", "success", "steps", "outcome",
    ]
    missing = set(ordered).difference(results.columns)
    if missing:
        raise ValueError(f"Cannot export; missing columns: {sorted(missing)}")
    return results[ordered].to_csv(index=False, float_format="%.8f").encode("utf-8")


def settings_to_json(settings: dict[str, Any]) -> bytes:
    payload = {
        "project": "Reinforcement Learning Agent",
        "data_kind": "fictional stochastic 8 by 8 grid and tabular Q-learning",
        "settings": settings,
        "seed_policy": (
            "training and evaluation seeds are separate; both policies replay identical evaluation seeds"
        ),
        "environment": (
            "up/right/down/left actions, walls, terminal hazards, step penalty, "
            "goal reward, 100-step limit"
        ),
        "learning": "epsilon-greedy tabular Q-learning with zero bootstrap after termination",
        "evaluation": "greedy frozen Q-table versus random policy over 100 episodes",
        "animation": "bounded replay, paused by default, with play, pause, step, and scrub controls",
        "claims": (
            "educational simulation only; no robotics, safety, performance-generalization, "
            "or deployment claims"
        ),
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
