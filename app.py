"""Streamlit dashboard for a reproducible stochastic-grid Q-learning experiment."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import generate_grid
from src.evaluation import learning_frame, run_scenario, scenario_table
from src.model import ACTION_NAMES, replay_episode
from src.preprocessing import cell_frame, goal_reachable, state_index
from src.visualization import evaluation_figure, grid_figure, learning_figure, outcome_figure
from src.workflow import (
    DEFAULT_SETTINGS,
    RESULT_FILTERS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
EVALUATION_SEED = 2026
REPLAY_DELAY_SECONDS = 0.22

st.set_page_config(
    page_title="Reinforcement Learning Agent",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="auto",
)
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label {
    display:inline-flex;
    align-items:center;
    width:fit-content;
    max-width:100%;
    color:#42DCE8;
    background:rgba(66,220,232,.08);
    border:1px solid rgba(66,220,232,.35);
    border-radius:999px;
    padding:7px 16px;
    font-size:11px;
    line-height:1.4;
    font-weight:700;
    letter-spacing:1.25px;
    text-transform:uppercase;
    white-space:normal;
    overflow-wrap:anywhere;
    margin:0 0 20px;
}
h1 {
    color:#F8FAFC!important;
    font-size:clamp(24px,4vw,44px)!important;
    font-weight:800!important;
    line-height:1.18!important;
    margin:0 0 8px!important;
}
</style>""",unsafe_allow_html=True)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22); --mono: "Cascadia Mono", Consolas, monospace;
}
.stApp { background: var(--navy); color: var(--heading); min-height: 100dvh; }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: Aptos, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.15rem, 4vw, 4.1rem); max-width: 1000px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 820px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-family: var(--mono); font-size: 0.80rem;
    font-variant-numeric: tabular-nums; border-top: 1px solid var(--border);
    padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] {
    color: var(--heading); font-size: 2rem; font-family: var(--mono); font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
.stButton button:disabled { opacity: 0.48; cursor: not-allowed; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
    box-shadow: 0 0 0 2px #080C16 !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
.playback-status {
    font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--cyan);
    padding: 0.55rem 0; min-height: 44px;
}
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: row; flex-wrap: wrap; gap: 0.35rem; }
    [data-testid="stRadio"] label { padding: 0.45rem 0.6rem; min-height: 44px; }
    h1 { font-size: 2rem; }
    .run-stamp { font-size: 0.72rem; overflow-wrap: anywhere; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating the fixed fictional grid…")
def load_grid(seed: int):
    return generate_grid(seed)


@st.cache_data(show_spinner="Training Q-learning and replaying 100 frozen-policy episodes…")
def cached_scenario(spec, slip: float, seed: int, training_episodes: int, epsilon_start: float):
    return run_scenario(
        spec,
        slip,
        seed=seed,
        training_episodes=training_episodes,
        epsilon_start=epsilon_start,
        evaluation_seed=EVALUATION_SEED,
    )


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def reset_replay() -> None:
    st.session_state.replay_step = 0
    st.session_state.playing = False


def regenerate_grid() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.selected_episode = 0
    reset_replay()


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.seed_input = defaults["seed"]
    for key in ("training_episodes", "epsilon_start", "slip", "result_filter", "replay_policy"):
        st.session_state[key] = defaults[key]
    st.session_state.selected_episode = defaults["selected_episode"]
    st.session_state.workflow = "5 · Compare"
    reset_replay()


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


def start_playback() -> None:
    if int(st.session_state.replay_step) >= int(st.session_state.replay_max):
        st.session_state.replay_step = 0
    st.session_state.playing = True


def pause_playback() -> None:
    st.session_state.playing = False


def sync_replay_scrub() -> None:
    st.session_state.replay_step = int(st.session_state.replay_scrub)
    st.session_state.playing = False


def move_replay(delta: int) -> None:
    bounded = int(
        np.clip(
            int(st.session_state.replay_step) + delta,
            0,
            int(st.session_state.replay_max),
        )
    )
    st.session_state.replay_step = bounded
    st.session_state.playing = False


for key, value in DEFAULT_SETTINGS.items():
    st.session_state.setdefault(key, value)
for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("seed_input", DEFAULT_SETTINGS["seed"]),
    ("show_case", False),
    ("replay_max", 0),
    ("replay_scrub", 0),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption(
        "The grid stays fixed until you explicitly regenerate it. Model settings retrain on the fixed grid."
    )
    st.number_input("Grid and training seed", min_value=1, max_value=999_999, key="seed_input")
    st.button("Regenerate grid and retrain", on_click=regenerate_grid, width="stretch")
    st.selectbox(
        "Training episodes",
        options=[500, 1_000, 2_000, 4_000, 8_000],
        format_func=lambda value: f"{value:,}",
        key="training_episodes",
        help="Bounded from 500 to 8,000 in the app; each episode has at most 100 environment steps.",
    )
    st.slider(
        "Initial exploration ε",
        min_value=0.05,
        max_value=1.0,
        step=0.05,
        key="epsilon_start",
        help="Epsilon decays linearly toward 0.02 during training.",
    )
    st.select_slider(
        "Movement slip",
        options=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50],
        key="slip",
        format_func=lambda value: (
            value if isinstance(value, str) and value.endswith("%") else f"{float(value):.0%}"
        ),
        help="Probability of replacing the chosen action with one of its two perpendicular actions.",
    )
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 2,000 training episodes, ε 0.60, and deterministic movement.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Evaluation is separate: seeds 2026–2125, exactly 100 episodes, frozen Q values. "
        "Both policies receive the same per-episode seeds."
    )
    st.caption("Fictional 8×8 grid · CPU only · educational simulation, not a robotics controller.")


spec = load_grid(int(st.session_state.active_seed))
seed = int(st.session_state.active_seed)
training_episodes = int(st.session_state.training_episodes)
epsilon_start = float(st.session_state.epsilon_start)
current_slip = float(st.session_state.slip)
scenario = cached_scenario(spec, current_slip, seed, training_episodes, epsilon_start)
deterministic = (
    scenario
    if current_slip == 0.0
    else cached_scenario(spec, 0.0, seed, training_episodes, epsilon_start)
)
slippery = (
    scenario
    if current_slip == 0.2
    else cached_scenario(spec, 0.2, seed, training_episodes, epsilon_start)
)
scenario_map = {0.0: deterministic, 0.2: slippery, current_slip: scenario}
comparison = scenario_table([deterministic, slippery, scenario], current_slip)
metrics = scenario.metrics
random_metrics = scenario.random_metrics
history = learning_frame(scenario.training.history)
cells = cell_frame(spec)

q_export = scenario.evaluation.copy()
q_export["policy"] = "greedy"
q_export["slip"] = current_slip
random_export = scenario.random_evaluation.copy()
random_export["policy"] = "random"
random_export["slip"] = current_slip
export_frame = pd.concat([q_export, random_export], ignore_index=True)

selected_episode = int(st.session_state.selected_episode)
evaluation_seed = EVALUATION_SEED + selected_episode
replay_policy = str(st.session_state.replay_policy)
replay_q = scenario.training.q_table if replay_policy == "greedy" else None
frames = replay_episode(
    spec,
    current_slip,
    replay_q,
    evaluation_seed=evaluation_seed,
    policy=replay_policy,
)
st.session_state.replay_max = len(frames) - 1
st.session_state.replay_step = int(
    np.clip(int(st.session_state.replay_step), 0, int(st.session_state.replay_max))
)
replay_step = int(st.session_state.replay_step)
current_frame = frames[replay_step]
current_state_id = state_index(spec, current_frame["state"])
current_q_values = scenario.training.q_table[current_state_id]
selected_evaluation = (
    scenario.evaluation if replay_policy == "greedy" else scenario.random_evaluation
).iloc[selected_episode]


def scenario_display(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    for column in ("success_rate", "timeout_rate", "hazard_rate"):
        display[column] = display[column].map(lambda value: f"{value:.0%}")
    for column in ("mean_return", "mean_steps"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display["slip"] = display["slip"].map(lambda value: f"{value:.0%}")
    display["epsilon_start"] = display["epsilon_start"].map(lambda value: f"{value:.2f}")
    display.columns = [
        "Method",
        "Slip",
        "Success",
        "Mean return",
        "Mean steps",
        "Timeouts",
        "Hazards",
        "Training episodes",
        "Initial ε",
    ]
    return display


@st.dialog("Reinforcement Learning Agent · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    st.markdown("## Executive summary")
    st.write(
        f"This fictional 8×8 grid compares actual tabular Q-learning with a random policy. "
        f"At {current_slip:.0%} movement slip, the frozen greedy policy reaches the goal in "
        f"{metrics['success_rate']:.0%} of 100 evaluation episodes, with mean return "
        f"{metrics['mean_return']:.3f} and {metrics['mean_steps']:.2f} mean steps. The random "
        f"policy succeeds in {random_metrics['success_rate']:.0%} of episodes with mean return "
        f"{random_metrics['mean_return']:.3f}."
    )
    st.markdown("## Problem")
    st.write(
        "An agent begins at row 7, column 0 and must reach row 0, column 7. Walls block movement; "
        "hazards terminate the episode with reward −8. The goal terminates with reward +10. "
        "Ordinary moves cost −0.04, and step 100 terminates an unfinished episode with reward −1. "
        "The design tests whether value learning discovers a safer, shorter policy under uncertainty."
    )
    st.markdown("## Data and preparation")
    st.write(
        f"Grid seed {seed} generates exactly 64 states, {len(spec.walls)} walls, and "
        f"{len(spec.hazards)} terminal hazards. Breadth-first search confirms a safe route before "
        f"training. The grid is fictional and remains fixed until regeneration. Training uses "
        f"{training_episodes:,} episodes beginning at seed {seed}; evaluation uses disjoint seeds "
        "2026–2125. Each policy sees the same evaluation seed for a given episode number."
    )
    st.markdown("## Method")
    st.write(
        f"The 64×4 Q-table starts at zero. Epsilon-greedy learning begins at ε {epsilon_start:.2f}, "
        "decays toward 0.02, and uses learning rate 0.15 with discount factor 0.95. A terminal "
        "transition has no bootstrap term. Evaluation never updates Q. With slip, the intended "
        "action is replaced by a perpendicular action with the specified probability; the RNG "
        "chooses either perpendicular direction with equal probability."
    )
    st.markdown("## Measured movement comparison")
    st.dataframe(scenario_display(comparison), hide_index=True, width="stretch")
    det = deterministic.metrics
    uncertain = slippery.metrics
    st.write(
        f"With deterministic movement, Q-learning succeeds in {det['success_rate']:.0%} of episodes "
        f"and averages {det['mean_steps']:.2f} steps. At 20% slip, success is "
        f"{uncertain['success_rate']:.0%}, mean return is {uncertain['mean_return']:.3f}, and mean "
        f"steps are {uncertain['mean_steps']:.2f}. Deterministic greedy episodes repeat exactly; "
        "the varying seeds matter when movement is stochastic or the policy is random."
    )
    st.markdown("## Limitations")
    st.write(
        "One tabular grid does not establish performance on other maps, robotics, safety, or real "
        "decision-making. The random baseline is intentionally weak here because nearby hazards "
        "end many episodes quickly. Exactly 100 episodes describe uncertainty in this fixed "
        "experiment; they are not a confidence guarantee. Reward choices and the safe-route design "
        "strongly shape what the agent learns. No customers, deployment, or business impact exist."
    )
    st.markdown("## Guided experiment")
    st.write(
        "Use Analysis to replay a selected evaluation seed with play, pause, step, back, and scrub "
        "controls. Evaluation inspects learning and outcome curves. Compare holds training data and "
        "settings fixed while contrasting 0% and 20% slip, then exports the current 100-episode "
        "results and reproducible settings."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Reinforcement Learning Agent")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Watch tabular Q-learning turn rewards into a policy, then stress the '
        "learned route with movement slip. Every replay is bounded, seeded, and compared with a "
        "random policy on identical evaluation episodes.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → replay the learned policy, then compare 0% and 20% slip.</p>',
        unsafe_allow_html=True,
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed grid · seed {seed} · 64 states · {len(spec.walls)} walls · '
    f'{len(spec.hazards)} hazards · slip {current_slip:.0%} · training episodes {training_episodes:,} · '
    f'evaluation seeds {EVALUATION_SEED}–{EVALUATION_SEED + 99}</div>',
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow


if workflow == "1 · Inputs":
    st.subheader("Frozen-policy results at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Q-learning success",
        f"{metrics['success_rate']:.0%}",
        delta=f"{metrics['success_rate'] - random_metrics['success_rate']:+.0%} vs random",
        delta_color="off",
    )
    kpi2.metric(
        "Mean return",
        f"{metrics['mean_return']:.3f}",
        delta=f"{metrics['mean_return'] - random_metrics['mean_return']:+.3f} vs random",
        delta_color="off",
    )
    kpi3.metric(
        "Mean steps",
        f"{metrics['mean_steps']:.2f}",
        delta=f"{metrics['mean_success_steps']:.2f} steps per success",
        delta_color="off",
    )
    kpi4.metric(
        "Random-policy success",
        f"{random_metrics['success_rate']:.0%}",
        delta=f"{random_metrics['hazard_rate']:.0%} end in hazards",
        delta_color="off",
    )
    st.subheader("The learned route is the interface")
    grid_col, learning_col = st.columns([1.1, 1])
    with grid_col:
        st.plotly_chart(
            grid_figure(spec, scenario.training.q_table, frames[:1], 0),
            config={"displayModeBar": False, "responsive": True},
        )
        st.caption(
            "Arrows are greedy actions from the trained Q-table. Walls stay in place; "
            "hazards and the goal are terminal. The orange outline marks the agent."
        )
    with learning_col:
        st.plotly_chart(
            learning_figure(history),
            config={"displayModeBar": False, "responsive": True},
        )
        rewards = pd.DataFrame(
            [
                {
                    "Event": "Ordinary move or blocked move",
                    "Reward": f"{spec.step_penalty:.2f}",
                    "Terminal": "No",
                },
                {"Event": "Reach goal", "Reward": f"{spec.goal_reward:.2f}", "Terminal": "Yes"},
                {"Event": "Enter hazard", "Reward": f"{spec.hazard_penalty:.2f}", "Terminal": "Yes"},
                {"Event": "Reach step 100", "Reward": f"{spec.timeout_penalty:.2f}", "Terminal": "Yes"},
            ]
        )
        st.dataframe(rewards, hide_index=True, width="stretch")
        st.button("Replay the selected evaluation episode", on_click=open_analysis, type="primary")
    st.markdown(
        f"**Reading the default:** deterministic greedy evaluation repeats the same 14-step route "
        f"in this default grid, so every episode has return {metrics['mean_return']:.2f}. "
        "That consistency is expected when both the policy and movement are deterministic; it is "
        "not evidence that the policy will generalize to another grid."
        if seed == 42 and current_slip == 0.0
        else f"**Current run:** Q-learning averages {metrics['mean_return']:.3f} return over 100 "
        f"episodes at {current_slip:.0%} slip; the random baseline averages "
        f"{random_metrics['mean_return']:.3f}."
    )
    with st.expander("Table alternative · current evaluation metrics"):
        st.dataframe(
            scenario_display(scenario_table([scenario], current_slip)), hide_index=True, width="stretch"
        )

elif workflow == "2 · Preparation":
    st.subheader("Inputs → validated states, transitions, and seeds")
    st.write(
        "The environment is validated before training. Breadth-first search uses safe cells only, "
        "so the goal must be reachable without crossing a wall or terminal hazard. Training and "
        "evaluation consume separate seed ranges, and the Q-table is frozen before evaluation."
    )
    quality_left, quality_right = st.columns([1, 1.25])
    with quality_left:
        st.markdown("### Environment checks")
        checks = pd.DataFrame(
            [
                {"Check": "Grid dimensions", "Value": "8 rows × 8 columns"},
                {"Check": "States / actions", "Value": "64 / 4"},
                {"Check": "Walls / hazards", "Value": f"{len(spec.walls)} / {len(spec.hazards)}"},
                {"Check": "Start → goal", "Value": f"{spec.start} → {spec.goal}"},
                {"Check": "Safe route exists", "Value": str(goal_reachable(spec))},
                {"Check": "Maximum steps per episode", "Value": str(spec.max_steps)},
                {"Check": "Training seed / first evaluation seed", "Value": f"{seed} / {EVALUATION_SEED}"},
                {"Check": "Evaluation episodes per policy", "Value": "100"},
                {"Check": "Q-table shape", "Value": str(scenario.training.q_table.shape)},
                {
                    "Check": "All Q values finite",
                    "Value": str(bool(np.isfinite(scenario.training.q_table).all())),
                },
            ]
        ).astype(str)
        st.dataframe(checks, hide_index=True, width="stretch")
    with quality_right:
        st.plotly_chart(
            grid_figure(spec, scenario.training.q_table, frames[:1], 0),
            config={"displayModeBar": False, "responsive": True},
        )
    st.markdown("### Cell dictionary and current values")
    st.dataframe(cells.head(16), hide_index=True, width="stretch")
    with st.expander("All 64 cell records"):
        st.dataframe(cells, hide_index=True, width="stretch")
    with st.expander("Table alternative · first eight Q-table rows"):
        q_preview = pd.DataFrame(scenario.training.q_table[:8], columns=ACTION_NAMES)
        q_preview.insert(0, "state", range(8))
        st.dataframe(q_preview, hide_index=True, width="stretch")
    st.info(
        "Simulation assumptions: a wall or boundary leaves the agent in its current cell but still "
        "consumes a step and ordinarily incurs the step penalty. A terminal goal, hazard, or timeout "
        "reward replaces the ordinary step penalty. Slip chooses either perpendicular direction "
        "with equal probability; it never reverses the intended action."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → policy arrows and bounded episode replay")
    st.write(
        "Choose one of the 100 evaluation episodes. Both policies use the same evaluation seed for "
        "that episode. Replay starts paused, never exceeds the terminal frame, and never updates Q."
    )
    select_col, policy_col = st.columns([1.25, 1])
    with select_col:
        st.slider(
            "Evaluation episode",
            min_value=0,
            max_value=99,
            key="selected_episode",
            on_change=reset_replay,
            help="Episode n uses evaluation seed 2026 + n for both policies.",
        )
    with policy_col:
        st.radio(
            "Replay policy",
            options=["greedy", "random"],
            format_func=lambda value: "Q-learning greedy" if value == "greedy" else "Random policy",
            horizontal=True,
            key="replay_policy",
            on_change=reset_replay,
        )
    st.markdown(
        f"<div class='decision-callout'><strong>Evaluation seed {evaluation_seed}</strong> · "
        f"policy {replay_policy}<br>Final outcome · <strong>{selected_evaluation['outcome']}</strong> "
        f"· return <strong>{selected_evaluation['return']:.3f}</strong> · terminal step "
        f"<strong>{int(selected_evaluation['steps'])}</strong></div>",
        unsafe_allow_html=True,
    )
    replay_grid, replay_detail = st.columns([1.2, 1])
    with replay_grid:
        st.plotly_chart(
            grid_figure(spec, scenario.training.q_table, frames, replay_step),
            config={"displayModeBar": False, "responsive": True},
        )
    with replay_detail:
        st.markdown("### Current state and Q values")
        st.markdown(
            f"<div class='playback-status'>STEP {replay_step:03d} / {st.session_state.replay_max:03d}<br>"
            f"STATE {current_frame['state']} · {current_frame['outcome'].upper()}</div>",
            unsafe_allow_html=True,
        )
        st.write(
            f"Applied action: **{current_frame['action'] or 'not yet taken'}** · "
            f"reward **{current_frame['reward']:.2f}** · cumulative return "
            f"**{current_frame['return']:.3f}**."
        )
        q_table = pd.DataFrame(
            {
                "Action": ACTION_NAMES,
                "Q value": current_q_values,
                "Greedy choice": [
                    "Yes" if action == int(np.argmax(current_q_values)) else "" for action in range(4)
                ],
            }
        )
        st.dataframe(q_table, hide_index=True, width="stretch")
        st.caption(
            "Arrows always show the learned greedy policy. During random replay, the cyan path "
            "can disagree with those arrows. During slip, the applied action can differ from the "
            "intended greedy action."
        )
    back_col, play_col, pause_col, step_col, reset_col = st.columns(5)
    back_col.button(
        "← Back",
        on_click=move_replay,
        args=(-1,),
        disabled=replay_step == 0,
        width="stretch",
    )
    play_col.button(
        "Play",
        on_click=start_playback,
        disabled=bool(st.session_state.playing),
        type="primary",
        width="stretch",
    )
    pause_col.button(
        "Pause",
        on_click=pause_playback,
        disabled=not st.session_state.playing,
        width="stretch",
    )
    step_col.button(
        "Step →",
        on_click=move_replay,
        args=(1,),
        disabled=replay_step == st.session_state.replay_max,
        width="stretch",
    )
    reset_col.button("Reset replay", on_click=reset_replay, width="stretch")
    st.session_state.replay_scrub = replay_step
    st.slider(
        "Scrub replay step",
        min_value=0,
        max_value=int(st.session_state.replay_max),
        key="replay_scrub",
        on_change=sync_replay_scrub,
        label_visibility="visible",
    )
    st.caption(
        f"Playback is {'running' if st.session_state.playing else 'paused'} · "
        f"bounded at step {st.session_state.replay_max}. Play advances one frame every "
        f"{REPLAY_DELAY_SECONDS:.2f} seconds and stops at the terminal frame."
    )
    with st.expander("Table alternative · every replay frame"):
        replay_table = pd.DataFrame(frames)
        replay_table["row"] = [coord[0] for coord in replay_table["state"]]
        replay_table["column"] = [coord[1] for coord in replay_table["state"]]
        st.dataframe(
            replay_table[["step", "row", "column", "action", "reward", "return", "outcome"]],
            hide_index=True,
            width="stretch",
        )

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → learning, frozen-policy returns, and outcomes")
    st.write(
        "Training history includes exploration and is not an unbiased test score. The evaluation "
        "charts below use a frozen greedy Q-table and a separate random policy, each over exactly "
        "100 episodes with seeds 2026–2125."
    )
    st.dataframe(scenario_display(scenario_table([scenario], current_slip)), hide_index=True, width="stretch")
    st.plotly_chart(
        learning_figure(history),
        config={"displayModeBar": False, "responsive": True},
    )
    st.plotly_chart(
        evaluation_figure(scenario.evaluation, scenario.random_evaluation, selected_episode),
        config={"displayModeBar": False, "responsive": True},
    )
    st.plotly_chart(
        outcome_figure(scenario.evaluation, scenario.random_evaluation),
        config={"displayModeBar": False, "responsive": True},
    )
    st.markdown(
        f"**What the curves show:** the selected episode is {selected_episode}, using seed "
        f"{evaluation_seed}. Q-learning has a {metrics['success_rate']:.0%} success rate and "
        f"{metrics['hazard_rate']:.0%} hazard rate; random has a "
        f"{random_metrics['success_rate']:.0%} success rate and {random_metrics['hazard_rate']:.0%} "
        f"hazard rate. Mean steps are not a stand-alone quality score: a fast hazard can produce "
        "fewer steps than a successful route, so return, success, and outcomes must be read together."
    )
    with st.expander("Table alternative · all 200 current-policy evaluation rows"):
        st.dataframe(export_frame, hide_index=True, width="stretch")
    st.info(
        "The random baseline's short episodes reflect early terminal hazards in this grid, not "
        "efficient navigation. Deterministic greedy evaluation repeats one trajectory; stochastic "
        "episodes reveal sensitivity to slip. These are fixed-simulation results, not confidence "
        "intervals for other environments."
    )

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → deterministic movement versus 20% slip")
    st.write(
        "Both required scenarios use the same fixed grid, training seed, episode count, exploration "
        "schedule, and evaluation seeds. Only movement uncertainty changes. A custom slip setting "
        "adds a third pair without replacing the 0% and 20% references."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 2,000 training episodes · initial ε 0.60 · 0% slip",
    )
    st.dataframe(scenario_display(comparison), hide_index=True, width="stretch")
    det = deterministic.metrics
    uncertain = slippery.metrics
    st.markdown(
        f"**Plain-language reading:** Q-learning success moves from **{det['success_rate']:.0%}** "
        f"at 0% slip to **{uncertain['success_rate']:.0%}** at 20% slip. Mean return changes from "
        f"**{det['mean_return']:.3f}** to **{uncertain['mean_return']:.3f}**, while mean steps "
        f"change from **{det['mean_steps']:.2f}** to **{uncertain['mean_steps']:.2f}**. The random "
        "reference is reported independently in every row; no gain is assumed before measurement."
    )
    current_settings = {
        "seed": seed,
        "training_episodes": training_episodes,
        "epsilon_start": epsilon_start,
        "slip": current_slip,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n"
            + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success("No settings changed: seed 42, 2,000 training episodes, initial ε 0.60, and 0% slip.")
    st.subheader("Export the current 100-episode evaluation")
    st.selectbox("Filter evaluation rows", RESULT_FILTERS, key="result_filter")
    filtered = filter_results(export_frame, st.session_state.result_filter)
    if filtered.empty:
        st.info("No records match this filter. Choose another filter; an empty CSV keeps its header.")
    st.write(
        f"**{len(filtered):,} evaluation rows** ready to export from the current {current_slip:.0%} "
        f"slip scenario. The unfiltered export contains 100 Q-learning and 100 random-policy rows."
    )
    export_settings = {
        **current_settings,
        "evaluation_seed_start": EVALUATION_SEED,
        "evaluation_seed_end": EVALUATION_SEED + 99,
        "evaluation_episodes_per_policy": 100,
        "selected_episode": selected_episode,
        "selected_evaluation_seed": evaluation_seed,
        "replay_policy": replay_policy,
        "result_filter": st.session_state.result_filter,
        "grid": {
            "size": spec.size,
            "start": list(spec.start),
            "goal": list(spec.goal),
            "walls": [list(coord) for coord in spec.walls],
            "hazards": [list(coord) for coord in spec.hazards],
            "step_penalty": spec.step_penalty,
            "goal_reward": spec.goal_reward,
            "hazard_penalty": spec.hazard_penalty,
            "timeout_penalty": spec.timeout_penalty,
            "max_steps": spec.max_steps,
        },
        "q_learning_metrics": metrics,
        "random_metrics": random_metrics,
        "q_values_frozen_during_evaluation": True,
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered evaluation · CSV",
        data=results_to_csv(filtered),
        file_name="reinforcement_learning_evaluation.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="reinforcement_learning_settings.json",
        mime="application/json",
        width="stretch",
    )
    st.caption(
        "Exports contain fictional simulation results only. They do not certify safety, robotics "
        "performance, generalization, customer impact, or deployment readiness."
    )

if st.session_state.playing:
    if workflow == "3 · Analysis" and replay_step < int(st.session_state.replay_max):
        time.sleep(REPLAY_DELAY_SECONDS)
        st.session_state.replay_step = replay_step + 1
        st.rerun()
    else:
        st.session_state.playing = False
