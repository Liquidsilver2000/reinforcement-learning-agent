"""Fictional grid generation, validation, reachability, and state indexing."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from data.generate_data import generate_grid
from src.model import GridWorld
from src.preprocessing import cell_frame, goal_reachable, state_coord, state_index, validate_grid


def test_default_grid_is_reproducible(spec):
    assert spec == generate_grid(42)
    assert spec.start == (7, 0)
    assert spec.goal == (0, 7)
    assert spec.max_steps == 100


def test_different_seed_changes_layout(spec):
    assert generate_grid(43) != spec


@pytest.mark.parametrize("seed", [0, 1_000_000, -1])
def test_invalid_generation_seed_is_rejected(seed):
    with pytest.raises(ValueError, match="seed must be"):
        generate_grid(seed)


def test_cell_frame_covers_every_exactly_once(spec):
    cells = cell_frame(spec)
    assert len(cells) == 64
    assert cells["state_index"].nunique() == 64
    assert cells["kind"].value_counts().to_dict() == {
        "open": 46,
        "wall": 10,
        "hazard": 6,
        "start": 1,
        "goal": 1,
    }


def test_cell_rewards_match_terminal_and_ordinary_events(spec):
    cells = cell_frame(spec).set_index("kind")
    assert cells.loc["goal", "step_reward"] == spec.goal_reward
    assert cells.loc["hazard", "step_reward"].eq(spec.hazard_penalty).all()
    assert cells.loc["open", "step_reward"].eq(spec.step_penalty).all()


def test_state_index_round_trip_covers_all_states(spec):
    for index in range(64):
        coord = state_coord(spec, index)
        assert state_index(spec, coord) == index
        assert coord == divmod(index, 8)


def test_default_goal_is_reachable(spec):
    assert goal_reachable(spec)
    validate_grid(spec)
    GridWorld(spec)


def test_unreachable_goal_is_detected(open_spec):
    blocked = replace(open_spec, walls=((6, 0), (7, 1)))
    assert not goal_reachable(blocked)
    with pytest.raises(ValueError, match="Goal is unreachable"):
        GridWorld(blocked)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"size": 7}, "8 by 8"),
        ({"start": (-1, 0)}, "inside"),
        ({"max_steps": 99}, "100-step"),
        ({"step_penalty": 0.0}, "Reward signs"),
        ({"hazard_penalty": 0.0}, "Reward signs"),
        ({"goal_reward": 0.0}, "Reward signs"),
    ],
)
def test_invalid_grid_configuration_is_rejected(open_spec, changes, message):
    with pytest.raises(ValueError, match=message):
        validate_grid(replace(open_spec, **changes))


def test_wall_hazard_overlap_is_rejected(open_spec):
    invalid = replace(open_spec, walls=((6, 0),), hazards=((6, 0),))
    with pytest.raises(ValueError, match="disjoint"):
        validate_grid(invalid)


@pytest.mark.parametrize("kind", ["start", "goal"])
def test_special_cells_cannot_be_hazards(open_spec, kind):
    changes = {"hazards": ((7, 0),)} if kind == "start" else {"hazards": ((0, 7),)}
    with pytest.raises(ValueError, match="cannot be blocked"):
        validate_grid(replace(open_spec, **changes))


def test_generation_uses_local_seeded_generator(spec):
    np.random.seed(123)
    before = np.random.get_state()[1][:5].copy()
    generate_grid(42)
    after = np.random.get_state()[1][:5]
    assert np.array_equal(before, after)
