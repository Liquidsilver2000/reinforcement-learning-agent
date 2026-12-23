"""Environment dynamics, actual Q-learning, frozen evaluation, and replay checks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.model import (
    ACTION_NAMES,
    GridWorld,
    episode_metrics,
    evaluate_policy,
    greedy_action,
    q_update,
    replay_episode,
    train_q_learning,
)


def test_four_actions_have_unique_names():
    assert ACTION_NAMES == ["up", "right", "down", "left"]
    assert len(set(ACTION_NAMES)) == 4


@pytest.mark.parametrize(
    ("state", "action"),
    [((0, 3), 0), ((3, 7), 1), ((7, 3), 2), ((3, 0), 3)],
)
def test_boundary_action_keeps_agent_inside(open_spec, state, action):
    result = GridWorld(open_spec).step(state, action, np.random.default_rng(1), 1)
    assert result.next_state == state
    assert result.reward == open_spec.step_penalty
    assert not result.done


def test_wall_blocks_movement_but_consumes_step(open_spec):
    spec = replace(open_spec, walls=((4, 5),))
    result = GridWorld(spec).step((5, 5), 0, np.random.default_rng(1), 1)
    assert result.next_state == (5, 5)
    assert result.reward == spec.step_penalty
    assert result.outcome == "moving"


def test_hazard_is_terminal_with_exact_reward(open_spec):
    spec = replace(open_spec, hazards=((6, 0),))
    result = GridWorld(spec).step(spec.start, 0, np.random.default_rng(1), 1)
    assert result.next_state == (6, 0)
    assert result.reward == -8.0
    assert result.done
    assert result.outcome == "hazard"


def test_goal_is_terminal_with_exact_reward(open_spec):
    spec = replace(open_spec, goal=(6, 0))
    result = GridWorld(spec).step(spec.start, 0, np.random.default_rng(1), 1)
    assert result.next_state == (6, 0)
    assert result.reward == 10.0
    assert result.done
    assert result.outcome == "goal"


def test_step_100_times_out_unfinished_episode(open_spec):
    result = GridWorld(open_spec).step((7, 0), 3, np.random.default_rng(1), 100)
    assert result.next_state == (7, 0)
    assert result.reward == -1.0
    assert result.done
    assert result.outcome == "timeout"


def test_goal_takes_precedence_over_timeout_on_step_100(open_spec):
    spec = replace(open_spec, goal=(6, 0))
    result = GridWorld(spec).step(spec.start, 0, np.random.default_rng(1), 100)
    assert result.outcome == "goal"
    assert result.reward == 10.0


def test_hazard_takes_precedence_over_timeout_on_step_100(open_spec):
    spec = replace(open_spec, hazards=((6, 0),))
    result = GridWorld(spec).step(spec.start, 0, np.random.default_rng(1), 100)
    assert result.outcome == "hazard"
    assert result.reward == -8.0


@pytest.mark.parametrize("action", [-1, 4, 10])
def test_invalid_action_is_rejected(open_spec, action):
    with pytest.raises(ValueError, match="action must be"):
        GridWorld(open_spec).step((7, 0), action, np.random.default_rng(1), 1)


@pytest.mark.parametrize("step_number", [0, 101, -1])
def test_invalid_step_number_is_rejected(open_spec, step_number):
    with pytest.raises(ValueError, match="step_number"):
        GridWorld(open_spec).step((7, 0), 0, np.random.default_rng(1), step_number)


@pytest.mark.parametrize("slip", [-0.01, 0.51])
def test_invalid_slip_is_rejected(open_spec, slip):
    with pytest.raises(ValueError, match="slip must be"):
        GridWorld(open_spec, slip)


def test_zero_slip_never_consumes_direction_change(open_spec):
    result = GridWorld(open_spec, 0.0).step((7, 0), 1, np.random.default_rng(5), 1)
    assert result.applied_action == 1
    assert result.next_state == (7, 1)


def test_slip_never_reverses_the_intended_action(open_spec):
    env = GridWorld(open_spec, 0.5)
    applied = [env.step((3, 3), 0, np.random.default_rng(seed), 1).applied_action for seed in range(100)]
    assert set(applied).issubset({0, 1, 3})
    assert {1, 3}.issubset(set(applied))
    assert 2 not in applied


def test_terminal_update_has_exactly_zero_bootstrap():
    q = np.zeros((2, 4))
    q[1] = [100.0, 80.0, 60.0, 40.0]
    updated = q_update(q, 0, 2, reward=2.0, next_state=1, done=True, alpha=0.5, gamma=0.9)
    assert updated == 1.0
    assert q[0, 2] == 1.0


def test_nonterminal_update_bootstraps_from_next_state_max():
    q = np.zeros((2, 4))
    q[1] = [100.0, 80.0, 60.0, 40.0]
    updated = q_update(q, 0, 2, reward=2.0, next_state=1, done=False, alpha=0.5, gamma=0.9)
    assert updated == 46.0


def test_q_update_changes_only_selected_state_action():
    q = np.zeros((2, 4))
    q_update(q, 0, 1, 1.0, 1, True, 0.2, 0.95)
    assert np.count_nonzero(q) == 1
    assert q[0, 1] == 0.2


def test_greedy_action_uses_first_action_on_tie():
    assert greedy_action(np.zeros((1, 4)), 0) == 0
    assert greedy_action(np.array([[0.0, 3.0, 2.0, 3.0]]), 0) == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"episodes": 499}, "episodes"),
        ({"episodes": 10_001}, "episodes"),
        ({"epsilon_start": 0.01}, "epsilon_start"),
        ({"epsilon_start": 1.01}, "epsilon_start"),
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": 1.01}, "alpha"),
        ({"gamma": -0.01}, "alpha"),
        ({"gamma": 1.0}, "alpha"),
    ],
)
def test_invalid_training_parameters_are_rejected(spec, kwargs, message):
    with pytest.raises(ValueError, match=message):
        train_q_learning(spec, 0.0, **kwargs)


def test_training_is_reproducible_and_bounded(spec):
    first = train_q_learning(spec, 0.2, episodes=500)
    second = train_q_learning(spec, 0.2, episodes=500)
    assert np.array_equal(first.q_table, second.q_table)
    pd.testing.assert_frame_equal(first.history, second.history)
    assert len(first.history) == 500
    assert first.history["steps"].between(1, 100).all()
    assert first.q_table.shape == (64, 4)
    assert np.isfinite(first.q_table).all()


def test_different_training_seed_changes_learning(spec):
    first = train_q_learning(spec, 0.2, seed=42, episodes=500)
    second = train_q_learning(spec, 0.2, seed=43, episodes=500)
    assert not np.array_equal(first.q_table, second.q_table)


def test_evaluation_uses_exactly_100_disjoint_seeds(deterministic):
    evaluated = deterministic.evaluation
    assert len(evaluated) == 100
    assert evaluated["evaluation_seed"].tolist() == list(range(2026, 2126))
    assert evaluated["episode"].tolist() == list(range(100))


def test_both_policies_receive_identical_evaluation_seeds(deterministic, slippery):
    for scenario in (deterministic, slippery):
        assert np.array_equal(
            scenario.evaluation["evaluation_seed"], scenario.random_evaluation["evaluation_seed"]
        )
        assert np.array_equal(scenario.evaluation["episode"], scenario.random_evaluation["episode"])


def test_evaluation_does_not_modify_q_values(spec, deterministic):
    before = deterministic.training.q_table.copy()
    result = evaluate_policy(spec, 0.2, deterministic.training.q_table, evaluation_seed=2026)
    assert len(result) == 100
    assert np.array_equal(before, deterministic.training.q_table)


def test_evaluation_rejects_any_other_episode_count(spec, deterministic):
    with pytest.raises(ValueError, match="exactly 100"):
        evaluate_policy(spec, 0.0, deterministic.training.q_table, episodes=99)


def test_replay_is_reproducible_and_cumulative(deterministic, spec):
    first = replay_episode(spec, 0.2, deterministic.training.q_table, 2026)
    second = replay_episode(spec, 0.2, deterministic.training.q_table, 2026)
    assert first == second
    assert len(first) <= 101
    assert first[0]["return"] == 0.0
    assert first[-1]["step"] == len(first) - 1
    rewards = np.array([frame["reward"] for frame in first[1:]])
    returns = np.array([frame["return"] for frame in first[1:]])
    assert np.allclose(returns, np.cumsum(rewards))


def test_replay_does_not_modify_q_values(spec, deterministic):
    before = deterministic.training.q_table.copy()
    replay_episode(spec, 0.2, deterministic.training.q_table, 2026)
    assert np.array_equal(before, deterministic.training.q_table)


def test_random_replay_is_reproducible_without_a_q_table(spec):
    assert replay_episode(spec, 0.2, None, 2026, "random") == replay_episode(
        spec, 0.2, None, 2026, "random"
    )


def test_replay_rejects_unknown_policy(spec, deterministic):
    with pytest.raises(ValueError, match="policy must be"):
        replay_episode(spec, 0.0, deterministic.training.q_table, 2026, "other")


def test_episode_metrics_include_success_steps_and_outcomes():
    episodes = pd.DataFrame(
        {
            "return": [10.0, -8.0, -1.0, 8.0],
            "success": [True, False, False, True],
            "steps": [14, 5, 100, 16],
            "outcome": ["goal", "hazard", "timeout", "goal"],
        }
    )
    metrics = episode_metrics(episodes)
    assert metrics["success_rate"] == 0.5
    assert metrics["mean_return"] == 2.25
    assert metrics["mean_steps"] == 33.75
    assert metrics["mean_success_steps"] == 15.0
    assert metrics["timeout_rate"] == 0.25
    assert metrics["hazard_rate"] == 0.25
    assert metrics["episodes"] == 4
