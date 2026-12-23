"""Scenario summaries, learning curves, filters, and portable exports."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation import learning_frame, scenario_table
from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)


def combined_results(scenario):
    learned = scenario.evaluation.copy()
    learned["policy"] = "greedy"
    learned["slip"] = scenario.slip
    random = scenario.random_evaluation.copy()
    random["policy"] = "random"
    random["slip"] = scenario.slip
    return pd.concat([learned, random], ignore_index=True)


def test_default_deterministic_measurements(deterministic):
    assert deterministic.metrics["success_rate"] == 1.0
    assert deterministic.metrics["mean_return"] == pytest.approx(9.48)
    assert deterministic.metrics["mean_steps"] == 14.0
    assert deterministic.metrics["timeout_rate"] == 0.0
    assert deterministic.metrics["hazard_rate"] == 0.0
    assert deterministic.random_metrics["success_rate"] == 0.0
    assert deterministic.random_metrics["hazard_rate"] == 1.0


def test_default_twenty_percent_slip_measurements(slippery):
    assert slippery.metrics["success_rate"] == pytest.approx(0.86)
    assert slippery.metrics["mean_return"] == pytest.approx(6.2336)
    assert slippery.metrics["mean_steps"] == pytest.approx(32.16)
    assert slippery.metrics["hazard_rate"] == pytest.approx(0.14)
    assert slippery.random_metrics["success_rate"] == 0.0


def test_scenario_table_has_two_required_policy_pairs(deterministic, slippery):
    table = scenario_table([deterministic, slippery, deterministic], 0.0)
    assert len(table) == 4
    assert table["method"].tolist() == [
        "Q-learning greedy · slip 0%",
        "Random policy · slip 0%",
        "Q-learning greedy · slip 20%",
        "Random policy · slip 20%",
    ]
    assert table["training_episodes"].tolist() == [2000, 0, 2000, 0]


def test_custom_slip_adds_an_independent_pair(spec, deterministic, slippery):
    from src.evaluation import run_scenario

    custom = run_scenario(spec, 0.1, training_episodes=500)
    table = scenario_table([deterministic, slippery, custom], 0.1)
    assert len(table) == 6
    assert set(table["slip"]) == {0.0, 0.1, 0.2}


def test_learning_frame_uses_requested_rolling_window(deterministic):
    frame = learning_frame(deterministic.training.history, window=50)
    assert len(frame) == 2000
    assert frame.loc[49, "rolling_return"] == pytest.approx(
        deterministic.training.history.loc[:49, "return"].mean()
    )
    assert frame["rolling_success"].between(0, 1).all()


@pytest.mark.parametrize("window", [4, 501])
def test_invalid_learning_window_is_rejected(deterministic, window):
    with pytest.raises(ValueError, match="window"):
        learning_frame(deterministic.training.history, window)


def test_reset_returns_independent_default_copy():
    changed = reset_settings()
    changed["slip"] = 0.5
    changed["playing"] = True
    assert reset_settings() == DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS["slip"] == 0.0
    assert not DEFAULT_SETTINGS["playing"]


def test_settings_changes_cover_all_experiment_controls():
    current = {"seed": 7, "training_episodes": 4000, "epsilon_start": 0.8, "slip": 0.2}
    assert settings_changes(current) == [
        "random seed: 42 → 7",
        "training episodes: 2,000 episodes → 4,000 episodes",
        "initial exploration: 0.60 → 0.80",
        "movement slip: 0% → 20%",
    ]


def test_unchanged_settings_have_no_change_message():
    assert settings_changes(reset_settings()) == []


def test_policy_filters_partition_all_rows(deterministic):
    frame = combined_results(deterministic)
    assert len(filter_results(frame, "All episodes")) == 200
    assert len(filter_results(frame, "Q-learning episodes")) == 100
    assert len(filter_results(frame, "Random-policy episodes")) == 100


def test_outcome_filters_use_actual_labels(deterministic):
    frame = combined_results(deterministic)
    assert len(filter_results(frame, "Successes")) == 100
    assert len(filter_results(frame, "Failures")) == 100
    assert len(filter_results(frame, "Hazards")) == 100
    assert filter_results(frame, "Timeouts").empty


def test_unknown_filter_is_rejected(deterministic):
    with pytest.raises(ValueError, match="Unknown result filter"):
        filter_results(combined_results(deterministic), "Not a filter")


def test_csv_round_trip_preserves_seed_policy_and_return(deterministic):
    frame = combined_results(deterministic)
    exported = pd.read_csv(io.BytesIO(results_to_csv(frame)))
    assert len(exported) == 200
    assert exported["evaluation_seed"].tolist() == frame["evaluation_seed"].tolist()
    assert exported["policy"].tolist() == frame["policy"].tolist()
    assert np.allclose(exported["return"], frame["return"])


def test_empty_csv_keeps_required_header(deterministic):
    frame = combined_results(deterministic).iloc[0:0]
    exported = pd.read_csv(io.BytesIO(results_to_csv(frame)))
    assert exported.empty
    assert list(exported.columns) == [
        "episode",
        "evaluation_seed",
        "policy",
        "slip",
        "return",
        "success",
        "steps",
        "outcome",
    ]


def test_csv_missing_required_column_is_rejected(deterministic):
    with pytest.raises(ValueError, match="missing columns"):
        results_to_csv(combined_results(deterministic).drop(columns="evaluation_seed"))


def test_json_round_trip_contains_reproducibility_rules():
    settings = {"seed": 42, "training_episodes": 2000, "epsilon_start": 0.6, "slip": 0.0}
    payload = json.loads(settings_to_json(settings))
    assert payload["project"] == "Reinforcement Learning Agent"
    assert payload["settings"] == settings
    assert "identical evaluation seeds" in payload["seed_policy"]
    assert "zero bootstrap" in payload["learning"]
    assert "100 episodes" in payload["evaluation"]
    assert "bounded replay" in payload["animation"]
    assert "educational simulation only" in payload["claims"]
