"""Accessible grid, learning-curve, and evaluation visualizations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data.generate_data import GridSpec
from src.model import ACTION_ARROWS
from src.preprocessing import cell_frame, state_coord

CYAN = "#42DCE8"
ORANGE = "#FFAD66"
PURPLE = "#B7A6FF"
GREEN = "#7EDB9A"
MUTED = "#9DB0C3"
TEXT = "#F4F8FB"
GRID = "rgba(112, 157, 171, 0.16)"


def style_figure(figure: go.Figure, height: int = 410) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 58, "r": 24, "t": 52, "b": 54},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": TEXT, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#101827", "font": {"color": TEXT}},
    )
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return figure


def grid_figure(
    spec: GridSpec,
    q_table: np.ndarray,
    frames: list[dict],
    current_step: int,
) -> go.Figure:
    figure = go.Figure()
    cells = cell_frame(spec)
    for kind, label, color, symbol, size in (
        ("open", "Open · policy arrow", "rgba(66,220,232,0.10)", "square", 27),
        ("wall", "Wall", "#334155", "square", 30),
        ("hazard", "Hazard · terminal", ORANGE, "x", 16),
        ("goal", "Goal", GREEN, "diamond", 19),
        ("start", "Start", CYAN, "square", 17),
    ):
        group = cells.loc[cells["kind"] == kind]
        customdata = group[["state_index", "kind"]]
        figure.add_trace(
            go.Scatter(
                x=group["column"],
                y=group["row"],
                mode="markers",
                name=label,
                marker={"size": size, "color": color, "symbol": symbol, "opacity": 0.9},
                customdata=customdata,
                hovertemplate="Cell %{y},%{x} · %{customdata[1]}<extra></extra>",
            )
        )
    arrows_x, arrows_y, arrows, values = [], [], [], []
    for state in range(spec.size * spec.size):
        coord = state_coord(spec, state)
        if coord in spec.walls or coord in spec.hazards or coord == spec.goal:
            continue
        row = q_table[state]
        best = int(np.argmax(row))
        arrows_x.append(coord[1])
        arrows_y.append(coord[0])
        arrows.append(ACTION_ARROWS[best])
        values.append(float(row[best]))
    figure.add_trace(
        go.Scatter(
            x=arrows_x,
            y=arrows_y,
            mode="text",
            text=arrows,
            name="Greedy action",
            textfont={"size": 16, "color": TEXT},
            customdata=np.array(values),
            hovertemplate="Best Q %{customdata:.3f}<extra></extra>",
            showlegend=False,
        )
    )
    bounded = frames[: current_step + 1]
    if bounded:
        figure.add_trace(
            go.Scatter(
                x=[frame["state"][1] for frame in bounded],
                y=[frame["state"][0] for frame in bounded],
                mode="lines+markers",
                name="Replay path",
                line={"color": CYAN, "width": 2.5},
                marker={"size": 7, "symbol": "circle"},
                customdata=[frame["step"] for frame in bounded],
                hovertemplate="Step %{customdata}<extra></extra>",
            )
        )
        current = bounded[-1]["state"]
        figure.add_trace(
            go.Scatter(
                x=[current[1]],
                y=[current[0]],
                mode="markers",
                name="Agent · current",
                marker={"size": 22, "symbol": "diamond-open", "color": ORANGE, "line": {"width": 3}},
                hovertemplate=f"Step {current_step}<extra></extra>",
            )
        )
    figure.update_xaxes(title="Column", dtick=1, range=[-0.65, spec.size - 0.35])
    figure.update_yaxes(title="Row", dtick=1, autorange="reversed", range=[spec.size - 0.35, -0.65])
    figure.update_layout(yaxis_scaleanchor="x")
    return style_figure(figure, height=540)


def learning_figure(history: pd.DataFrame) -> go.Figure:
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=history["episode"],
            y=history["return"],
            mode="lines",
            name="Episode return",
            line={"color": "rgba(66,220,232,0.06)", "width": 1},
            showlegend=False,
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=history["episode"],
            y=history["rolling_return"],
            mode="lines",
            name="Rolling return",
            line={"color": CYAN, "width": 2.5},
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=history["episode"],
            y=history["rolling_success"],
            mode="lines",
            name="Rolling success",
            line={"color": ORANGE, "width": 2, "dash": "dot"},
        ),
        secondary_y=True,
    )
    figure.update_xaxes(title="Training episode")
    figure.update_yaxes(title="Return", secondary_y=False)
    figure.update_yaxes(title="Success rate", secondary_y=True, range=[0, 1.03], tickformat=".0%")
    return style_figure(figure, height=390)


def evaluation_figure(
    evaluation: pd.DataFrame,
    random_evaluation: pd.DataFrame,
    selected_episode: int,
) -> go.Figure:
    figure = go.Figure()
    for frame, name, color, symbol in (
        (evaluation, "Q-learning", CYAN, "circle"),
        (random_evaluation, "Random", PURPLE, "x"),
    ):
        rolling = frame["return"].rolling(5, min_periods=1).mean()
        figure.add_trace(
            go.Scatter(
                x=frame["episode"],
                y=rolling,
                mode="lines+markers",
                name=f"{name} · 5-episode mean",
                line={"color": color, "width": 2},
                marker={"size": 5, "symbol": symbol},
                customdata=frame[["return", "success", "steps"]],
                hovertemplate=(
                    "Episode %{x}<br>Return %{customdata[0]:.3f}<br>Steps %{customdata[2]}<extra></extra>"
                ),
            )
        )
    figure.add_vline(x=selected_episode, line_color=ORANGE, line_width=2, annotation_text="Selected")
    figure.update_xaxes(title="Evaluation episode · identical seeds")
    figure.update_yaxes(title="Return")
    return style_figure(figure, height=390)


def outcome_figure(evaluation: pd.DataFrame, random_evaluation: pd.DataFrame) -> go.Figure:
    outcomes = ["goal", "hazard", "timeout"]
    figure = go.Figure()
    for frame, name, color in ((evaluation, "Q-learning", CYAN), (random_evaluation, "Random", PURPLE)):
        counts = frame["outcome"].value_counts()
        figure.add_trace(
            go.Bar(
                x=outcomes,
                y=[counts.get(outcome, 0) for outcome in outcomes],
                name=name,
                marker={"color": color},
                text=[counts.get(outcome, 0) for outcome in outcomes],
                textposition="outside",
            )
        )
    figure.update_layout(barmode="group")
    figure.update_xaxes(title="Episode outcome")
    figure.update_yaxes(title="Episodes", range=[0, 105])
    return style_figure(figure, height=350)
