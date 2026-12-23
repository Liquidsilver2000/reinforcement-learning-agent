"""Shared deterministic fixtures for grid-world tests."""

from __future__ import annotations

import pytest

from data.generate_data import GridSpec, generate_grid
from src.evaluation import run_scenario


@pytest.fixture(scope="session")
def spec():
    return generate_grid(42)


@pytest.fixture(scope="session")
def deterministic(spec):
    return run_scenario(spec, 0.0)


@pytest.fixture(scope="session")
def slippery(spec):
    return run_scenario(spec, 0.2)


@pytest.fixture()
def open_spec():
    return GridSpec(size=8, start=(7, 0), goal=(0, 7), walls=(), hazards=())
