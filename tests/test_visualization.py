"""Chart-structure checks for accessible table-backed visualizations."""

from __future__ import annotations

from src.evaluation import learning_frame
from src.model import replay_episode
from src.visualization import evaluation_figure, grid_figure, learning_figure, outcome_figure


def test_grid_has_policy_arrows_for_every_actionable_state(spec, deterministic):
    frames = replay_episode(spec, 0.0, deterministic.training.q_table, 2026)
    figure = grid_figure(spec, deterministic.training.q_table, frames, 0)
    arrow_trace = next(trace for trace in figure.data if trace.name == "Greedy action")
    assert len(arrow_trace.x) == 47
    assert figure.layout.yaxis.autorange == "reversed"
    assert figure.layout.height == 540


def test_grid_replay_path_is_bounded_at_current_step(spec, slippery):
    frames = replay_episode(spec, 0.2, slippery.training.q_table, 2026)
    figure = grid_figure(spec, slippery.training.q_table, frames, 3)
    path = next(trace for trace in figure.data if trace.name == "Replay path")
    agent = next(trace for trace in figure.data if trace.name == "Agent · current")
    assert len(path.x) == 4
    assert list(path.customdata) == [0, 1, 2, 3]
    assert agent.x[0] == frames[3]["state"][1]
    assert agent.y[0] == frames[3]["state"][0]


def test_learning_chart_has_return_and_success_views(deterministic):
    history = learning_frame(deterministic.training.history)
    figure = learning_figure(history)
    assert len(figure.data) == 3
    assert figure.data[1].name == "Rolling return"
    assert figure.data[2].name == "Rolling success"
    assert figure.layout.yaxis2.range == (0, 1.03)


def test_evaluation_chart_marks_selected_episode(deterministic):
    figure = evaluation_figure(deterministic.evaluation, deterministic.random_evaluation, 7)
    assert len(figure.data) == 2
    assert figure.layout.shapes[0].x0 == 7
    assert figure.data[0].name.startswith("Q-learning")
    assert figure.data[1].name.startswith("Random")


def test_outcome_chart_counts_goal_hazard_and_timeout(deterministic):
    figure = outcome_figure(deterministic.evaluation, deterministic.random_evaluation)
    assert list(figure.data[0].x) == ["goal", "hazard", "timeout"]
    assert list(figure.data[0].y) == [100, 0, 0]
    assert list(figure.data[1].y) == [0, 100, 0]
    assert figure.layout.barmode == "group"
